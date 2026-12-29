#include "engine/models/higgs_audio_tts/generator.h"

#include "engine/framework/debug/profiler.h"
#include "engine/framework/debug/trace.h"
#include "engine/framework/runtime/kv_cache.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/sampling/torch_random.h"
#include "engine/models/higgs_audio_tts/codebooks.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::models::higgs_audio_tts {
namespace {

using Clock = std::chrono::steady_clock;

class TokenLimitError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

void validate_generation_options(const HiggsGenerationOptions & options) {
    if (options.max_tokens <= 0) {
        throw std::runtime_error("Higgs TTS max_tokens must be positive after default resolution");
    }
    if (!(options.temperature > 0.0F)) {
        throw std::runtime_error("Higgs TTS temperature must be positive");
    }
    if (options.top_p.has_value() && !(*options.top_p > 0.0F)) {
        throw std::runtime_error("Higgs TTS top_p must be positive");
    }
    if (options.top_k.has_value() && *options.top_k < 0) {
        throw std::runtime_error("Higgs TTS top_k must be non-negative");
    }
    if (!(options.repetition_penalty > 0.0F) || !std::isfinite(options.repetition_penalty)) {
        throw std::runtime_error("Higgs TTS repetition_penalty must be finite and positive");
    }
}

size_t flat_index(int64_t frame, int64_t codebook, int64_t codebooks) {
    return static_cast<size_t>(frame * codebooks + codebook);
}

struct HiggsPromptInput {
    std::vector<int32_t> token_ids;
    std::vector<int32_t> reference_positions;
};

struct HiggsPreparedPrompt {
    HiggsPromptInput prompt;
    HiggsARPrefillInput ar_input;
    int64_t prefix_steps = 0;
};

HiggsPromptInput make_prompt_input(const HiggsPromptEncoding & prompt,
                                   int64_t delayed_reference_frames,
                                   const HiggsConfig & config) {
    HiggsPromptInput input;
    input.token_ids = prompt.token_ids;
    input.reference_positions.reserve(static_cast<size_t>(delayed_reference_frames));
    for (int64_t position = 0; position < static_cast<int64_t>(input.token_ids.size());
         ++position) {
        if (input.token_ids[static_cast<size_t>(position)] == config.audio_token_id) {
            input.reference_positions.push_back(static_cast<int32_t>(position));
            input.token_ids[static_cast<size_t>(position)] = 0;
        }
    }
    if (static_cast<int64_t>(input.reference_positions.size()) != delayed_reference_frames) {
        throw std::runtime_error("Higgs TTS prompt audio placeholder count does "
                                 "not match delayed reference codes");
    }
    return input;
}

HiggsPreparedPrompt make_prepared_prompt(const HiggsPromptEncoding & prompt,
                                         const std::vector<int32_t> & delayed_reference_codes,
                                         int64_t delayed_reference_frames,
                                         const HiggsConfig & config) {
    HiggsPreparedPrompt prepared;
    prepared.prompt = make_prompt_input(prompt, delayed_reference_frames, config);
    const int64_t prompt_steps = static_cast<int64_t>(prepared.prompt.token_ids.size());
    prepared.ar_input.steps = prompt_steps;
    prepared.ar_input.text_tokens = prepared.prompt.token_ids;
    prepared.ar_input.fused_code_ids.assign(
        static_cast<size_t>(prompt_steps * config.audio.num_codebooks), 0);
    prepared.ar_input.text_gate.assign(static_cast<size_t>(prompt_steps), 0.0F);
    prepared.ar_input.code_gate.assign(static_cast<size_t>(prompt_steps), 0.0F);
    size_t reference_row = 0;
    for (int64_t position = 0; position < prompt_steps; ++position) {
        if (reference_row < prepared.prompt.reference_positions.size() &&
            prepared.prompt.reference_positions[reference_row] == position) {
            for (int64_t codebook = 0; codebook < config.audio.num_codebooks; ++codebook) {
                const int32_t code = delayed_reference_codes[flat_index(
                    static_cast<int64_t>(reference_row), codebook, config.audio.num_codebooks)];
                if (code < 0 || code >= config.audio.vocab_size) {
                    throw std::runtime_error(
                        "Higgs TTS AR prefill codebook token is outside vocabulary");
                }
                prepared.ar_input
                    .fused_code_ids[flat_index(position, codebook, config.audio.num_codebooks)] =
                    static_cast<int32_t>(code + codebook * config.audio.vocab_size);
            }
            prepared.ar_input.code_gate[static_cast<size_t>(position)] = 1.0F;
            ++reference_row;
        } else {
            const int32_t text_token = prepared.prompt.token_ids[static_cast<size_t>(position)];
            if (text_token < 0 || text_token >= config.text.vocab_size) {
                throw std::runtime_error("Higgs TTS AR prefill text token is outside vocabulary");
            }
            prepared.ar_input.text_gate[static_cast<size_t>(position)] = 1.0F;
        }
    }
    if (reference_row != prepared.prompt.reference_positions.size()) {
        throw std::runtime_error(
            "Higgs TTS prompt prefill did not consume all reference code rows");
    }
    if (!prepared.prompt.reference_positions.empty()) {
        prepared.prefix_steps =
            static_cast<int64_t>(prepared.prompt.reference_positions.back()) + 1;
    }
    return prepared;
}

} // namespace

HiggsGenerator::HiggsGenerator(std::shared_ptr<const HiggsAssets> assets,
                               std::shared_ptr<HiggsQwen3ARRuntime> ar,
                               std::shared_ptr<HiggsCodecRuntime> codec,
                               size_t ar_decode_graph_arena_bytes,
                               bool reuse_reference_kv,
                               size_t reference_kv_cache_slots)
    : assets_([&]() {
          if (assets == nullptr) {
              throw std::runtime_error("Higgs TTS generator requires assets");
          }
          return std::move(assets);
      }()),
      ar_([&]() {
          if (ar == nullptr) {
              throw std::runtime_error("Higgs TTS generator requires AR runtime");
          }
          return std::move(ar);
      }()),
      codec_([&]() {
          if (codec == nullptr) {
              throw std::runtime_error("Higgs TTS generator requires codec runtime");
          }
          return std::move(codec);
      }()),
      tokenizer_(assets_),
      ar_decode_graph_arena_bytes_(ar_decode_graph_arena_bytes),
      reuse_reference_kv_(reuse_reference_kv),
      reference_prefix_slots_(reference_kv_cache_slots) {
    if (ar_decode_graph_arena_bytes_ == 0) {
        throw std::runtime_error("Higgs TTS generator graph arena bytes must be non-zero");
    }
}

void HiggsGenerator::replace_kv_cache(int64_t steps, bool preserve_state) {
    prefill_graph_.reset();
    if (ar_->backend_type() != core::BackendType::Cuda) {
        const auto state = preserve_state ? ar_kv_cache_->export_state() : runtime::TransformerKVState{};
        decode_graph_.reset();
        ar_kv_cache_ = std::make_unique<HiggsQwen3KVCache>(ar_, steps);
        if (preserve_state) {
            ar_kv_cache_->import_state(state);
        }
        return;
    }
    std::unique_ptr<HiggsQwen3KVCache> next_cache;
    std::unique_ptr<HiggsQwen3DecodeGraph> next_graph;
    // Match the original capacity exactly: changing attention tensor sizes or
    // retaining a different reference prefix can change sampled audio. One
    // spare lets repeated requests reuse allocation and graph capture safely.
    if (spare_kv_cache_ && spare_kv_cache_->can_run(*ar_, steps) &&
        spare_kv_cache_->cache_steps() == steps) {
        next_cache = std::move(spare_kv_cache_);
        next_graph = std::move(spare_decode_graph_);
    } else {
        spare_decode_graph_.reset();
        spare_kv_cache_.reset();
        next_cache = std::make_unique<HiggsQwen3KVCache>(ar_, steps);
    }
    if (preserve_state) {
        next_cache->retain_prefix(0);
        next_cache->copy_from(*ar_kv_cache_);
    }
    spare_decode_graph_ = std::move(decode_graph_);
    spare_kv_cache_ = std::move(ar_kv_cache_);
    ar_kv_cache_ = std::move(next_cache);
    decode_graph_ = std::move(next_graph);
}

void HiggsGenerator::prepare(const HiggsGenerationRequest & request) {
    const auto & config = assets_->config;
    const bool has_reference = request.reference_frames > 0 || !request.reference_codes.empty();
    if (has_reference) {
        if (request.reference_frames <= 0 ||
            request.reference_codebooks != config.audio.num_codebooks) {
            throw std::runtime_error("Higgs TTS generation requires reference codes "
                                     "shaped [frames, num_codebooks]");
        }
        if (static_cast<int64_t>(request.reference_codes.size()) !=
            request.reference_frames * request.reference_codebooks) {
            throw std::runtime_error("Higgs TTS generation reference code count mismatch");
        }
    } else if (request.reference_codebooks != 0) {
        throw std::runtime_error(
            "Higgs TTS generation got reference codebooks without reference codes");
    }
    validate_generation_options(request.options);
    const int64_t delayed_reference_frames =
        has_reference
            ? higgs_delayed_frame_count(request.reference_frames, request.reference_codebooks)
            : 0;
    std::vector<int32_t> delayed_reference_codes;
    if (has_reference) {
        delayed_reference_codes = apply_higgs_delay_pattern(
            request.reference_codes, request.reference_frames, request.reference_codebooks);
    }
    const HiggsPromptEncoding prompt = tokenizer_.encode_prompt({
        request.text,
        request.reference_text,
        delayed_reference_frames,
    });
    const auto prepared =
        make_prepared_prompt(prompt, delayed_reference_codes, delayed_reference_frames, config);
    const int64_t prompt_steps = prepared.ar_input.steps;
    if (prompt_steps + request.options.max_tokens > config.text.max_position_embeddings) {
        throw std::runtime_error("Higgs TTS generation exceeds text model max_position_embeddings");
    }
    // Reference-prefix KV reuse is resolved per generate() call from the
    // request itself; nothing to prime here beyond validation.
}

HiggsGenerationResult HiggsGenerator::generate(
    const HiggsGenerationRequest & request,
    runtime::StreamingAudioController<int32_t> * stream) {
    if (stream != nullptr || !request.options.retry_on_token_limit) {
        return generate_once(request, stream);
    }

    try {
        return generate_once(request, nullptr);
    } catch (const TokenLimitError &) {
        auto retry_request = request;
        if (retry_request.options.seed.has_value()) {
            *retry_request.options.seed += 1;
        }
        // The failed attempt may have used cached suffix prefill: make the
        // retry recompute the full prompt KV instead of reusing a prefix.
        live_reference_prefix_.reset();
        suppress_reference_kv_reuse_ = true;
        engine::debug::trace_log_scalar("higgs_audio_tts.generator.retry_on_token_limit", true);
        return generate_once(retry_request, nullptr);
    }
}

HiggsGenerationResult HiggsGenerator::generate_once(
    const HiggsGenerationRequest & request,
    runtime::StreamingAudioController<int32_t> * stream) {
    const auto & config = assets_->config;
    const bool has_reference = request.reference_frames > 0 || !request.reference_codes.empty();
    if (has_reference) {
        if (request.reference_frames <= 0 ||
            request.reference_codebooks != config.audio.num_codebooks) {
            throw std::runtime_error("Higgs TTS generation requires reference codes "
                                     "shaped [frames, num_codebooks]");
        }
        if (static_cast<int64_t>(request.reference_codes.size()) !=
            request.reference_frames * request.reference_codebooks) {
            throw std::runtime_error("Higgs TTS generation reference code count mismatch");
        }
    } else if (request.reference_codebooks != 0) {
        throw std::runtime_error(
            "Higgs TTS generation got reference codebooks without reference codes");
    }
    validate_generation_options(request.options);
    engine::debug::trace_log_scalar("higgs_audio_tts.request.text", request.text);
    engine::debug::trace_log_scalar("higgs_audio_tts.request.reference_text", request.reference_text);
    engine::debug::trace_log_scalar("higgs_audio_tts.request.text_chars", request.text.size());
    engine::debug::trace_log_scalar("higgs_audio_tts.request.reference_text_chars",
                                    request.reference_text.size());
    engine::debug::trace_log_scalar("higgs_audio_tts.request.max_tokens",
                                    request.options.max_tokens);
    engine::debug::trace_log_scalar("higgs_audio_tts.request.temperature", request.options.temperature);
    engine::debug::trace_log_scalar("higgs_audio_tts.request.top_p",
                                    request.options.top_p.has_value() ?
                                        std::to_string(*request.options.top_p) : "none");
    engine::debug::trace_log_scalar("higgs_audio_tts.request.top_k",
                                    request.options.top_k.has_value() ?
                                        std::to_string(*request.options.top_k) : "none");
    engine::debug::trace_log_scalar("higgs_audio_tts.request.repetition_penalty",
                                    request.options.repetition_penalty);
    engine::debug::trace_log_scalar("higgs_audio_tts.request.has_seed", request.options.seed.has_value());
    engine::debug::trace_log_scalar("higgs_audio_tts.request.seed",
                                    request.options.seed.has_value() ?
                                        std::to_string(*request.options.seed) : "none");
    if (has_reference) {
        engine::debug::trace_log_i32("higgs_audio_tts.request.reference_codes",
                                     {request.reference_frames, request.reference_codebooks},
                                     request.reference_codes);
    }

    // The retry flag applies to exactly one attempt.
    const bool reuse_reference_kv =
        reuse_reference_kv_ && !std::exchange(suppress_reference_kv_reuse_, false);

    ReferenceKey reference_key;
    ReferencePrefixSlot * matching_reference_slot = nullptr;
    std::vector<int32_t> delayed_reference_codes_storage;
    const std::vector<int32_t> * delayed_reference_codes = &delayed_reference_codes_storage;
    int64_t delayed_reference_frames = 0;
    if (has_reference) {
        reference_key.reference_text = request.reference_text;
        reference_key.reference_codes = request.reference_codes;
        reference_key.reference_frames = request.reference_frames;
        reference_key.reference_codebooks = request.reference_codebooks;
        matching_reference_slot = reuse_reference_kv_ ? reference_prefix_slots_.find(reference_key) : nullptr;
        if (matching_reference_slot != nullptr) {
            delayed_reference_codes = &matching_reference_slot->delayed_reference_codes;
            delayed_reference_frames = matching_reference_slot->delayed_reference_frames;
        } else {
            delayed_reference_codes_storage = apply_higgs_delay_pattern(
                request.reference_codes, request.reference_frames, request.reference_codebooks);
            delayed_reference_frames =
                higgs_delayed_frame_count(request.reference_frames, request.reference_codebooks);
        }
    }
    const HiggsPromptEncoding prompt = tokenizer_.encode_prompt({
        request.text,
        request.reference_text,
        delayed_reference_frames,
    });
    engine::debug::trace_log_scalar("higgs_audio_tts.prompt.text_tokens", prompt.text_ids.size());
    engine::debug::trace_log_i32("higgs_audio_tts.prompt.text_ids",
                                 {static_cast<int64_t>(prompt.text_ids.size())},
                                 prompt.text_ids);
    engine::debug::trace_log_scalar("higgs_audio_tts.prompt.reference_text_tokens",
                                    prompt.reference_text_ids.size());
    engine::debug::trace_log_i32("higgs_audio_tts.prompt.reference_text_ids",
                                 {static_cast<int64_t>(prompt.reference_text_ids.size())},
                                 prompt.reference_text_ids);
    const auto prepared =
        make_prepared_prompt(prompt, *delayed_reference_codes, delayed_reference_frames, config);
    engine::debug::trace_log_scalar("higgs_audio_tts.prompt.tokens", prepared.prompt.token_ids.size());
    engine::debug::trace_log_i32("higgs_audio_tts.prompt.token_ids",
                                 {static_cast<int64_t>(prepared.prompt.token_ids.size())},
                                 prepared.prompt.token_ids);
    engine::debug::trace_log_scalar("higgs_audio_tts.prompt.delayed_reference_rows",
                                    delayed_reference_frames);
    engine::debug::trace_log_i32("higgs_audio_tts.prompt.delayed_reference_codes",
                                 {delayed_reference_frames, config.audio.num_codebooks},
                                 *delayed_reference_codes);
    engine::debug::trace_log_i32("higgs_audio_tts.ar.prefill.text_tokens",
                                 {prepared.ar_input.steps},
                                 prepared.ar_input.text_tokens);
    engine::debug::trace_log_i32("higgs_audio_tts.ar.prefill.fused_code_ids",
                                 {prepared.ar_input.steps, config.audio.num_codebooks},
                                 prepared.ar_input.fused_code_ids);
    engine::debug::trace_log_f32("higgs_audio_tts.ar.prefill.text_gate",
                                 {prepared.ar_input.steps},
                                 prepared.ar_input.text_gate);
    engine::debug::trace_log_f32("higgs_audio_tts.ar.prefill.code_gate",
                                 {prepared.ar_input.steps},
                                 prepared.ar_input.code_gate);
    const int64_t prompt_steps = prepared.ar_input.steps;
    if (prompt_steps + request.options.max_tokens > config.text.max_position_embeddings) {
        throw std::runtime_error("Higgs TTS generation exceeds text model max_position_embeddings");
    }

    const auto prefill_start = Clock::now();
    // A prefix is reusable only if it is exactly this prompt's prefix. The AR
    // cache may still hold it (live), or a saved copy of it may exist.
    const auto prefix_tokens_match = [&prepared](const std::vector<int32_t> & prefix_tokens) {
        return static_cast<int64_t>(prefix_tokens.size()) == prepared.prefix_steps &&
               std::equal(prefix_tokens.begin(), prefix_tokens.end(), prepared.prompt.token_ids.begin());
    };
    const bool live_prefix_match =
        reuse_reference_kv && has_reference && prepared.prefix_steps > 0 &&
        live_reference_prefix_.has_value() &&
        ReferenceKeyEqual{}(live_reference_prefix_->key, reference_key) &&
        live_reference_prefix_->prefix_steps == prepared.prefix_steps &&
        prefix_tokens_match(live_reference_prefix_->prefix_tokens);
    const bool saved_prefix_match =
        matching_reference_slot != nullptr && prepared.prefix_steps > 0 &&
        matching_reference_slot->prefix_steps == prepared.prefix_steps &&
        prefix_tokens_match(matching_reference_slot->prefix_tokens);
    const bool reference_cache_hit = live_prefix_match || (reuse_reference_kv && saved_prefix_match);
    engine::debug::trace_log_scalar("higgs_audio_tts.generator.reference_prefix_cache_hit", reference_cache_hit);
    engine::debug::trace_log_scalar("higgs_audio_tts.generator.reference_prefix_steps", prepared.prefix_steps);
    const int64_t max_cache_steps = prompt_steps + request.options.max_tokens;
    const int64_t initial_cache_steps =
        engine::runtime::bucketed_cache_steps(prompt_steps, request.options.max_tokens);
    const bool cache_rebuild =
        ar_kv_cache_ == nullptr || !ar_kv_cache_->can_run(*ar_, initial_cache_steps) ||
        ar_kv_cache_->cache_steps() != initial_cache_steps;
    // The AR cache still holds this reference's prefix at rows [0, prefix_steps).
    const bool live_reference_kv =
        !cache_rebuild && live_prefix_match && ar_kv_cache_->valid_steps() >= prepared.prefix_steps;
    // Otherwise a saved copy can be imported into the (possibly rebuilt) cache.
    const bool restorable_reference_kv =
        reuse_reference_kv && saved_prefix_match && !live_reference_kv &&
        matching_reference_slot->prefix_kv.current_end == prepared.prefix_steps;
    const bool reference_kv_cache_hit = live_reference_kv || restorable_reference_kv;
    live_reference_prefix_.reset();
    if (cache_rebuild) {
        replace_kv_cache(initial_cache_steps, false);
    }
    int64_t prefill_start_step = 0;
    if (live_reference_kv) {
        prefill_start_step = prepared.prefix_steps;
        ar_kv_cache_->retain_prefix(prefill_start_step);
    } else if (restorable_reference_kv) {
        const auto restore_start = Clock::now();
        prefill_start_step = prepared.prefix_steps;
        ar_kv_cache_->import_state(matching_reference_slot->prefix_kv);
        engine::debug::timing_log_scalar("higgs_audio_tts.generator.reference_kv_restore_ms",
                                         engine::debug::elapsed_ms(restore_start, Clock::now()));
    } else {
        ar_kv_cache_->reset();
    }
    engine::debug::trace_log_scalar("higgs_audio_tts.generator.reference_kv_cache_hit", reference_kv_cache_hit);
    engine::debug::trace_log_scalar("higgs_audio_tts.generator.reference_kv_cache_live", live_reference_kv);
    engine::debug::trace_log_scalar("higgs_audio_tts.generator.reference_kv_cache_restored", restorable_reference_kv);
    engine::debug::trace_log_scalar("higgs_audio_tts.generator.prefill_start_step", prefill_start_step);
    engine::debug::trace_log_scalar("higgs_audio_tts.generator.prefill_run_steps", prompt_steps - prefill_start_step);
    engine::debug::trace_log_scalar("higgs_audio_tts.generator.kv_cache_steps", initial_cache_steps);
    engine::debug::trace_log_scalar("higgs_audio_tts.generator.kv_cache_rebuild", cache_rebuild);
    if (prefill_graph_ == nullptr ||
        !prefill_graph_->matches(*ar_, prompt_steps, prefill_start_step)) {
        prefill_graph_.reset();
        prefill_graph_ = std::make_unique<HiggsQwen3PrefillGraph>(
            ar_, prompt_steps, prefill_start_step, ar_kv_cache_.get(), ar_decode_graph_arena_bytes_);
    }
    auto prefill_output = prefill_graph_->run(prepared.ar_input, prefill_start_step);
    if (stream == nullptr) {
        prefill_graph_.reset();
    }
    if (decode_graph_ == nullptr || !decode_graph_->can_run(*ar_, ar_kv_cache_->cache_steps())) {
        decode_graph_ = std::make_unique<HiggsQwen3DecodeGraph>(
            ar_, ar_kv_cache_->cache_steps(), *ar_kv_cache_, ar_decode_graph_arena_bytes_);
    }
    if (!prefill_output.wrote_cache) {
        decode_graph_->import_prefill_state(prefill_output.kv_state);
    }
    if (reuse_reference_kv_ && keep_reference_prefix_copies() && has_reference && prepared.prefix_steps > 0 &&
        !saved_prefix_match && ar_kv_cache_->valid_steps() >= prepared.prefix_steps) {
        // The reference's rows are in the cache (directly or via the prefill
        // state import) and no current copy exists yet: keep one for later
        // requests that come back to this reference after another one was served.
        const auto save_start = Clock::now();
        ReferencePrefixSlot saved;
        saved.delayed_reference_codes = *delayed_reference_codes;
        saved.delayed_reference_frames = delayed_reference_frames;
        saved.prefix_tokens.assign(
            prepared.prompt.token_ids.begin(),
            prepared.prompt.token_ids.begin() + static_cast<ptrdiff_t>(prepared.prefix_steps));
        saved.prefix_steps = prepared.prefix_steps;
        saved.prefix_kv = ar_kv_cache_->export_prefix(prepared.prefix_steps);
        reference_prefix_slots_.put(reference_key, std::move(saved));
        engine::debug::timing_log_scalar("higgs_audio_tts.generator.reference_kv_save_ms",
                                         engine::debug::elapsed_ms(save_start, Clock::now()));
    }
    engine::debug::trace_log_scalar("higgs_audio_tts.generator.reference_kv_slots",
                                    static_cast<int64_t>(reference_prefix_slots_.size()));
    // After any successful prefill the cache holds this reference's prefix,
    // retry attempts included.
    if (reuse_reference_kv_ && has_reference && prepared.prefix_steps > 0) {
        live_reference_prefix_ = LiveReferencePrefix{
            reference_key,
            std::vector<int32_t>(
                prepared.prompt.token_ids.begin(),
                prepared.prompt.token_ids.begin() + static_cast<ptrdiff_t>(prepared.prefix_steps)),
            prepared.prefix_steps,
        };
    }
    HiggsARDecodeOutput prefill = std::move(prefill_output.output);
    engine::debug::timing_log_scalar("higgs_audio_tts.generator.prefill_ms",
                                     engine::debug::elapsed_ms(prefill_start, Clock::now()));
    engine::debug::trace_log_f32("higgs_audio_tts.sampler.prefill_logits",
                                 {config.audio.num_codebooks, config.audio.vocab_size},
                                 prefill.codebook_logits);

    HiggsCodebookSampler sampler(config.audio.num_codebooks, config.audio.vocab_size);
    HiggsSamplerState state = sampler.make_state();
    HiggsSamplingOptions sampling;
    sampling.temperature = request.options.temperature;
    sampling.top_p = request.options.top_p;
    sampling.top_k = request.options.top_k;
    sampling.filter_nan_logits = request.options.filter_nan_logits;
    // Python accepts repetition_penalty on the public speech request, but the
    // Higgs audio-codebook sampler does not consume it.
    sampling.has_seed = request.options.seed.has_value();
    sampling.seed = request.options.seed.value_or(runtime::random_u64_seed());
    std::mt19937 fallback_rng(static_cast<uint32_t>(sampling.seed));
    sampling.fallback_rng = &fallback_rng;
    if (!sampling.has_seed && !cuda_sampling_policy_.has_value()) {
        cuda_sampling_policy_ = engine::sampling::resolve_torch_cuda_sampling_policy(
            ar_->backend_type(),
            ar_->device(),
            "higgs_audio_tts.cuda_sampling_policy",
            "Higgs TTS",
            engine::sampling::TorchCudaSamplingPolicyFailureMode::FallbackToDefault);
    }
    if (cuda_sampling_policy_.has_value()) {
        sampling.cuda_policy = *cuda_sampling_policy_;
    }
    engine::debug::trace_log_scalar("higgs_audio_tts.sampler.temperature", sampling.temperature);
    engine::debug::trace_log_scalar("higgs_audio_tts.sampler.has_seed", sampling.has_seed);
    engine::debug::trace_log_scalar("higgs_audio_tts.sampler.seed", sampling.seed);
    engine::debug::trace_log_scalar("higgs_audio_tts.sampler.top_p",
                                    sampling.top_p.has_value() ? std::to_string(*sampling.top_p)
                                                               : "none");
    engine::debug::trace_log_scalar("higgs_audio_tts.sampler.top_k",
                                    sampling.top_k.has_value() ? std::to_string(*sampling.top_k)
                                                               : "none");
    HiggsGenerationResult result;
    result.delayed_codes.reserve(
        static_cast<size_t>(request.options.max_tokens * config.audio.num_codebooks));
    const auto & first_sampled = sampler.step(prefill.codebook_logits.data(),
                                              static_cast<int64_t>(prefill.codebook_logits.size()),
                                              state,
                                              sampling);
    engine::debug::trace_log_i32("higgs_audio_tts.sampler.first_output_codes",
                                 {static_cast<int64_t>(first_sampled.size())},
                                 first_sampled);
    result.delayed_codes.insert(
        result.delayed_codes.end(), first_sampled.begin(), first_sampled.end());
    result.delayed_frames += 1;

    const auto decode_start = Clock::now();
    HiggsARDecodeOutput decoded;
    decoded.codebook_logits.reserve(
        static_cast<size_t>(config.audio.num_codebooks * config.audio.vocab_size));
    bool logged_decode_step_timing = false;
    std::vector<int32_t> stream_frame;
    if (stream != nullptr) {
        stream_frame.resize(static_cast<size_t>(config.audio.num_codebooks));
    }
    double sampler_total_ms = 0.0;
    HiggsARDecodeTiming decode_timing_total;
    decode_graph_->begin_decode_run();
    while (!state.generation_done && result.delayed_frames < request.options.max_tokens) {
        if (ar_kv_cache_->valid_steps() >= ar_kv_cache_->cache_steps()) {
            decode_timing_total.add(decode_graph_->timing());
            const int64_t grown_cache_steps =
                std::min(max_cache_steps,
                         std::max(ar_kv_cache_->cache_steps() * 2, ar_kv_cache_->valid_steps() + 1));
            if (grown_cache_steps <= ar_kv_cache_->cache_steps()) {
                throw std::runtime_error("Higgs TTS AR cache cannot grow");
            }
            // A failed state import can leave the grown cache partially populated.
            auto live_reference = std::move(live_reference_prefix_);
            live_reference_prefix_.reset();
            replace_kv_cache(grown_cache_steps, true);
            live_reference_prefix_ = std::move(live_reference);
            engine::debug::trace_log_scalar("higgs_audio_tts.generator.kv_cache_grown_steps", grown_cache_steps);
            if (decode_graph_ == nullptr) {
                decode_graph_ = std::make_unique<HiggsQwen3DecodeGraph>(
                    ar_, ar_kv_cache_->cache_steps(), *ar_kv_cache_, ar_decode_graph_arena_bytes_);
            }
            decode_graph_->begin_decode_run();
        }
        HiggsARDecodeInput input;
        input.use_last_codes = state.delay_count > 0;
        input.last_codes = state.last_codes;
        const auto step_start = Clock::now();
        decode_graph_->run_step_into(input, decoded, !logged_decode_step_timing);
        if (!logged_decode_step_timing) {
            engine::debug::timing_log_scalar("higgs_audio_tts.generator.decode.step0.ar_ms",
                                             engine::debug::elapsed_ms(step_start, Clock::now()));
        }
        const auto sample_start = Clock::now();
        const auto & sampled = sampler.step(decoded.codebook_logits.data(),
                                            static_cast<int64_t>(decoded.codebook_logits.size()),
                                            state,
                                            sampling);
        sampler_total_ms += engine::debug::elapsed_ms(sample_start, Clock::now());
        if (!logged_decode_step_timing) {
            engine::debug::timing_log_scalar("higgs_audio_tts.generator.decode.step0.sampler_ms",
                                             sampler_total_ms);
            logged_decode_step_timing = true;
        }
        if (!sampled.empty() && sampled.front() != kHiggsStopCode) {
            result.delayed_codes.insert(result.delayed_codes.end(), sampled.begin(), sampled.end());
            result.delayed_frames += 1;
            if (stream != nullptr && result.delayed_frames >= config.audio.num_codebooks) {
                const int64_t frame = result.delayed_frames - config.audio.num_codebooks;
                for (int64_t book = 0; book < config.audio.num_codebooks; ++book) {
                    const int32_t code = result.delayed_codes[flat_index(
                        frame + book, book, config.audio.num_codebooks)];
                    stream_frame[static_cast<size_t>(book)] =
                        code >= config.audio.vocab_size - 2 ? 0 : code;
                }
                stream->push(stream_frame);
            }
        }
    }
    decode_timing_total.add(decode_graph_->timing());
    engine::debug::timing_log_scalar("higgs_audio_tts.ar.decode.steps", decode_timing_total.steps);
    engine::debug::timing_log_scalar("higgs_audio_tts.ar.decode.input_upload_ms", decode_timing_total.input_upload_ms);
    engine::debug::timing_log_scalar("higgs_audio_tts.ar.decode.mask_upload_ms", decode_timing_total.mask_upload_ms);
    engine::debug::timing_log_scalar("higgs_audio_tts.ar.decode.graph.compute_ms", decode_timing_total.graph_compute_ms);
    engine::debug::timing_log_scalar("higgs_audio_tts.ar.decode.output_read_ms", decode_timing_total.output_read_ms);
    engine::debug::timing_log_scalar("higgs_audio_tts.generator.decode.sampler_ms", sampler_total_ms);
    engine::debug::timing_log_scalar("higgs_audio_tts.generator.decode_ms",
                                     engine::debug::elapsed_ms(decode_start, Clock::now()));
    if (!state.generation_done) {
        if (!request.options.allow_incomplete_generation) {
            throw TokenLimitError(
                "Higgs TTS generation reached max_tokens (" + std::to_string(request.options.max_tokens) +
                ") before EOC for this text chunk; raise it with --max-tokens on the CLI or "
                "the \"max_tokens\" request option on the server, or lower --text-chunk-size / "
                "\"text_chunk_size\" so each chunk needs fewer generated frames");
        }
        const std::string warning =
            "Higgs TTS generation reached max_tokens (" + std::to_string(request.options.max_tokens) +
            ") before EOC for this text chunk; returning incomplete audio because "
            "allow_incomplete_generation=true. Audio may be truncated or contain silence/noise.";
        engine::debug::log_message(engine::debug::LogLevel::Warning, "higgs_audio_tts", warning);
        if (!engine::debug::log_enabled()) {
            std::cerr << "[warning][higgs_audio_tts] " << warning << '\n';
        }
    }

    result.raw_codes = reverse_higgs_delay_pattern(
        result.delayed_codes, result.delayed_frames, config.audio.num_codebooks);
    result.raw_frames = result.delayed_frames - (config.audio.num_codebooks - 1);
    engine::debug::trace_log_i32("higgs_audio_tts.generator.delayed_codes",
                                 {result.delayed_frames, config.audio.num_codebooks},
                                 result.delayed_codes);
    const int64_t delayed_head_rows = std::min<int64_t>(result.delayed_frames, 8);
    engine::debug::trace_log_i32("higgs_audio_tts.generator.delayed_codes_head8",
                                 {delayed_head_rows, config.audio.num_codebooks},
                                 std::vector<int32_t>(
                                     result.delayed_codes.begin(),
                                     result.delayed_codes.begin() +
                                         static_cast<std::ptrdiff_t>(
                                             delayed_head_rows * config.audio.num_codebooks)));
    const int32_t codec_vocab = static_cast<int32_t>(config.audio.vocab_size - 2);
#ifdef _OPENMP
#pragma omp parallel for if (static_cast<int64_t>(result.raw_codes.size()) > 1024)
#endif
    for (int64_t index = 0; index < static_cast<int64_t>(result.raw_codes.size()); ++index) {
        int32_t & code = result.raw_codes[static_cast<size_t>(index)];
        if (code >= codec_vocab) {
            code = 0;
        }
    }
    engine::debug::trace_log_i32("higgs_audio_tts.generator.raw_codes_for_codec",
                                 {result.raw_frames, config.audio.num_codebooks},
                                 result.raw_codes);
    if (stream == nullptr) {
        const auto codec_start = Clock::now();
        result.audio =
            codec_->decode_codes(result.raw_codes, result.raw_frames, config.audio.num_codebooks);
        engine::debug::trace_log_f32("higgs_audio_tts.codec.decode.output_audio",
                                     {result.audio.samples},
                                     result.audio.values);
        engine::debug::timing_log_scalar("higgs_audio_tts.generator.codec_decode_ms",
                                         engine::debug::elapsed_ms(codec_start, Clock::now()));
        codec_->release_runtime_graphs();
    }
    return result;
}

} // namespace engine::models::higgs_audio_tts
