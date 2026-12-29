#pragma once

#include "engine/models/higgs_audio_tts/ar.h"
#include "engine/models/higgs_audio_tts/codec.h"
#include "engine/models/higgs_audio_tts/sampler.h"
#include "engine/models/higgs_audio_tts/tokenizer_text.h"
#include "engine/framework/runtime/cache_slots.h"
#include "engine/framework/runtime/kv_cache.h"
#include "engine/framework/runtime/streaming_audio.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::models::higgs_audio_tts {

struct HiggsGenerationOptions {
    int64_t max_tokens = 2048;
    bool allow_incomplete_generation = false;
    float temperature = 1.0F;
    std::optional<float> top_p;
    std::optional<int64_t> top_k;
    bool filter_nan_logits = false;
    float repetition_penalty = 1.0F;
    std::optional<uint64_t> seed;
    bool retry_on_token_limit = false;
};

struct HiggsGenerationRequest {
    std::string text;
    std::string reference_text;
    std::vector<int32_t> reference_codes;
    int64_t reference_frames = 0;
    int64_t reference_codebooks = 0;
    HiggsGenerationOptions options;
};

struct HiggsGenerationResult {
    HiggsCodecDecodeOutput audio;
    std::vector<int32_t> delayed_codes;
    int64_t delayed_frames = 0;
    std::vector<int32_t> raw_codes;
    int64_t raw_frames = 0;
};

class HiggsGenerator {
public:
    // reuse_reference_kv: keep the reference prompt KV between requests.
    // reference_kv_cache_slots: how many distinct reference prompts keep a
    // saved KV prefix (LRU). 1 keeps only the reference currently in the AR
    // cache; larger values let requests that alternate between references
    // (e.g. a narrator and a character voice) skip the reference prefill too.
    HiggsGenerator(std::shared_ptr<const HiggsAssets> assets,
                   std::shared_ptr<HiggsQwen3ARRuntime> ar,
                   std::shared_ptr<HiggsCodecRuntime> codec,
                   size_t ar_decode_graph_arena_bytes,
                   bool reuse_reference_kv = true,
                   size_t reference_kv_cache_slots = 1);

    void prepare(const HiggsGenerationRequest & request);
    HiggsGenerationResult generate(
        const HiggsGenerationRequest & request,
        runtime::StreamingAudioController<int32_t> * stream = nullptr);

private:
    HiggsGenerationResult generate_once(
        const HiggsGenerationRequest & request,
        runtime::StreamingAudioController<int32_t> * stream);
    void replace_kv_cache(int64_t steps, bool preserve_state);
    // With a single slot a saved copy can never be restored (the next
    // different reference evicts it), so only larger caches pay for copies.
    bool keep_reference_prefix_copies() const {
        return reuse_reference_kv_ && reference_prefix_slots_.capacity() > 1;
    }

    // Identity of a reference prompt (what the saved KV is keyed on).
    struct ReferenceKey {
        std::string reference_text;
        std::vector<int32_t> reference_codes;
        int64_t reference_frames = 0;
        int64_t reference_codebooks = 0;
    };

    struct ReferenceKeyEqual {
        bool operator()(const ReferenceKey & lhs, const ReferenceKey & rhs) const noexcept {
            return lhs.reference_text == rhs.reference_text &&
                   lhs.reference_codes == rhs.reference_codes &&
                   lhs.reference_frames == rhs.reference_frames &&
                   lhs.reference_codebooks == rhs.reference_codebooks;
        }
    };

    // A saved reference prompt: the derived prompt pieces plus a host copy
    // of the AR KV rows [0, prefix_steps) that a later request can import
    // instead of re-prefilling the reference.
    struct ReferencePrefixSlot {
        std::vector<int32_t> delayed_reference_codes;
        int64_t delayed_reference_frames = 0;
        std::vector<int32_t> prefix_tokens;
        int64_t prefix_steps = 0;
        runtime::TransformerKVState prefix_kv;
    };

    // The reference whose prefix the AR cache currently holds at rows
    // [0, prefix_steps), with enough of its prompt to recognize it again.
    struct LiveReferencePrefix {
        ReferenceKey key;
        std::vector<int32_t> prefix_tokens;
        int64_t prefix_steps = 0;
    };

    std::shared_ptr<const HiggsAssets> assets_;
    std::shared_ptr<HiggsQwen3ARRuntime> ar_;
    std::shared_ptr<HiggsCodecRuntime> codec_;
    HiggsTextTokenizer tokenizer_;
    size_t ar_decode_graph_arena_bytes_ = 0;
    const bool reuse_reference_kv_;
    runtime::CacheSlots<ReferenceKey, ReferencePrefixSlot, ReferenceKeyEqual> reference_prefix_slots_;
    std::optional<LiveReferencePrefix> live_reference_prefix_;
    bool suppress_reference_kv_reuse_ = false;
    std::optional<HiggsCudaSamplingPolicy> cuda_sampling_policy_;
    std::unique_ptr<HiggsQwen3KVCache> ar_kv_cache_;
    std::unique_ptr<HiggsQwen3PrefillGraph> prefill_graph_;
    std::unique_ptr<HiggsQwen3DecodeGraph> decode_graph_;
    // Keep one previous capacity for repeated requests that grow their cache.
    // The graph must be destroyed before the cache that it references.
    std::unique_ptr<HiggsQwen3KVCache> spare_kv_cache_;
    std::unique_ptr<HiggsQwen3DecodeGraph> spare_decode_graph_;
};

} // namespace engine::models::higgs_audio_tts
