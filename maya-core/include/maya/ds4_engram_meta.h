// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/modules.md
#pragma once

#include "gguf_view.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace maya::ds4 {

// Lets a maya_gguf_view be read by the reader-agnostic helpers below.
class gguf_view_reader {
public:
    explicit gguf_view_reader(const maya_gguf_view &g) : g_(g) {}

    bool get_u32(const std::string &key, uint32_t &out) const {
        if (!g_.meta_u64) return false;
        uint64_t value = 0;
        if (g_.meta_u64(g_.context, key.c_str(), &value) != 1 || value > UINT32_MAX) return false;
        out = static_cast<uint32_t>(value);
        return true;
    }

    bool get_array(const std::string &key, std::vector<uint64_t> &out) const {
        if (!g_.meta_array) return false;
        uint32_t count = 0;
        if (g_.meta_array(g_.context, key.c_str(), nullptr, 0, &count) != 1) return false;
        std::vector<uint64_t> values(count);
        if (count > 0 && g_.meta_array(g_.context, key.c_str(), values.data(), count, &count) != 1) return false;
        out = std::move(values);
        return true;
    }

private:
    const maya_gguf_view &g_;
};

inline std::vector<uint32_t> layers_u32(const std::vector<uint64_t> &raw) {
    std::vector<uint32_t> out;
    out.reserve(raw.size());
    for (uint64_t v : raw) out.push_back(static_cast<uint32_t>(v));
    return out;
}

// Reads the Engram geometry into cfg.engram_max_ngram, cfg.engram_heads, cfg.engram_head_dim and
// cfg.engram_layers. Unsloth-converted deepseek41 GGUFs spell the geometry `ple.layers`,
// `ple.ngram_size`, `ple.heads_per_ngram`, `embedding_length_per_layer_input` and `ple.head_dim`;
// Maya's own exporter writes the `engram.*` keys. An explicit `engram.*` key wins and the `ple.*`
// spelling fills only where `engram.*` carries no entries. A field neither spelling provides keeps
// the value the config already holds, so the hardcoded defaults stay at the call sites. A width that
// only the shared `per_layer_token_embd.weight` tensor carries stays a call-site concern.
//
// `reader` needs bool get_u32(const std::string &, uint32_t &) const and
// bool get_array(const std::string &, std::vector<uint64_t> &) const; loader::gguf_source satisfies
// this directly and gguf_view_reader adapts the module-side view.
template <class Reader, class Cfg>
void read_engram_metadata(const Reader &reader, const std::string &p, Cfg &cfg) {
    uint32_t value = 0;
    if (reader.get_u32(p + "engram.max_ngram_size", value)) {
        cfg.engram_max_ngram = value;
    } else if (reader.get_u32(p + "ple.ngram_size", value)) {
        cfg.engram_max_ngram = value;
    }
    if (reader.get_u32(p + "engram.head_count", value)) {
        cfg.engram_heads = value;
    } else if (reader.get_u32(p + "ple.heads_per_ngram", value)) {
        cfg.engram_heads = value;
    }
    if (reader.get_u32(p + "engram.head_dim", value)) {
        cfg.engram_head_dim = value;
    } else if (reader.get_u32(p + "embedding_length_per_layer_input", value)) {
        cfg.engram_head_dim = value;
    } else if (reader.get_u32(p + "ple.head_dim", value)) {
        cfg.engram_head_dim = value;
    }

    std::vector<uint64_t> raw;
    if (reader.get_array(p + "engram.layers", raw) && !raw.empty()) {
        cfg.engram_layers = layers_u32(raw);
    } else if (reader.get_array(p + "ple.layers", raw) && !raw.empty()) {
        cfg.engram_layers = layers_u32(raw);
    } else {
        cfg.engram_layers.clear();
    }
}

}  // namespace maya::ds4
