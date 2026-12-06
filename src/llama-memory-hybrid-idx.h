#pragma once

#include "llama-memory-hybrid.h"

#include <array>
#include <limits>
#include <memory>
#include <unordered_map>
#include <vector>

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache that holds one indexer key per token, for hybrid
// architectures with block-sparse attention layers (qwen4exp QSA).
// The indexer cache is a side buffer addressed by the cells of the attention cache: same
// size, padding, stream count and slots, so cell j is the same token in both.

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
        const llama_model & model,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   gdn_replay_req,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx);

    // out of line, kpool_layout is incomplete here
    ~llama_memory_hybrid_idx();

    // [TAG_QSA_KPOOL] the k-pool size the indexer cache will use for a K cache of type_k, 0 for the old QSA path
    // (a turbo K cache, LLAMA_QSA_KPOOL=0, or a model without uniform whole pools)
    static uint32_t kpool_for(const llama_hparams & hparams, ggml_type type_k);

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid_idx specific API
    //

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    // [TAG_PLE_HISTORY]
    // The qwen4exp PLE hash of a token mixes in the ple_ngram_size - 1 tokens before it, which
    // a decode ubatch does not carry. It lives here because it is per-context per-sequence
    // state: it must follow the seq_* operations and the state blob, like the caches next to it.
    struct ple_history {
        // position the next token of this sequence must have; -1 means the window is not trusted
        llama_pos next_pos = -1;

        // the tokens at [next_pos - toks.size(), next_pos), oldest first, at most ple_ngram_size - 1 + LLAMA_PLE_HIST_SLACK (the slack covers rejected drafts)
        // it can be shorter near a sequence start or after a rewind; the caller pads the front with EOS
        std::vector<llama_token> toks;
    };

    // history for seq_id, default-constructed (and so untrusted) on first use
    // const because set_input updates it through a const memory context
    ple_history & ple_hist_get(llama_seq_id seq_id) const;

    // [TAG_QSA_KPOOL]
    // qwen4exp QSA keeps each pooled indexer key in the idx cache (row = raw key | pooled key) and re-pools only new or edited pools.
    // A pool is kpool consecutive cells of a sequence in (pos, cell) order. 0 means the old path: every ubatch pools all cells again.
    uint32_t get_kpool() const { return mem_idx ? hparams_idx.indexer_kpool : 0; }

    struct kpool_layout;

    // extend the layout with the cells the current ubatch wrote, or rebuild what an edit staled
    const kpool_layout & kpool_layout_update(const llama_ubatch & ubatch, const llama_kv_cache::slot_info & sinfo);
    const kpool_layout & kpool_layout_get() const;

    // a sequence edit regroups the pools from some position on, which stales every pooled key there; POS_CLEAN means none
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    void mem_idx_stale_clear() { mem_idx_stale.fill(POS_CLEAN); }

private:
    // forget seq_id (or, for seq_id < 0, everything) in every cache at once, so that a restore
    // that failed partway cannot leave the indexer cache holding cells the attention cache does
    // not. seq_id < 0 drops the whole context, as the caches themselves do on a failed restore.
    void state_drop(llama_seq_id seq_id);

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // llama_kv_cache keeps a reference to what it is given
    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_idx;

    // [TAG_QSA_KPOOL] unique_ptr because kpool_layout is incomplete here
    std::unique_ptr<kpool_layout> kpool_lay;

    stale_pos_t mem_idx_stale;

    // seq_id < 0 stales every sequence, p0 <= 0 stales the whole sequence
    void mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0);

    // the position an edit at p0 stales the sequence from
    llama_pos mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const;

    // [TAG_PLE_HISTORY] empty for every architecture but qwen4exp, the only one that asks for a history
    mutable std::unordered_map<llama_seq_id, ple_history> ple_hist;

    // the seq_* halves of the history bookkeeping, one per llama_memory_i operation
    void ple_hist_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1);
    void ple_hist_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1);
    void ple_hist_keep(llama_seq_id seq_id);
    void ple_hist_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift);
    void ple_hist_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1);

    void ple_hist_state_write(llama_io_write_i & io, llama_seq_id seq_id) const;
    void ple_hist_state_read (llama_io_read_i  & io, llama_seq_id seq_id);
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    // [TAG_QSA_KPOOL] views of the raw keys and the pooled keys of one idx cache layer, over all streams
    class kpool_access {
    public:
        ggml_tensor * gather_raw(ggml_tensor * idxs) const;
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const;
        ggml_tensor * gather_pooled(ggml_tensor * idxs) const;

    private:
        friend class llama_memory_hybrid_idx_context;

        kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd);

        ggml_context * ctx;
        ggml_tensor  * raw;
        ggml_tensor  * pooled;
    };

    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    // out of line, kpool_state is incomplete here
    ~llama_memory_hybrid_idx_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer, and for the update contexts, which build no sparse graph
    const llama_kv_cache_context * get_idx() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // [TAG_PLE_HISTORY] the per-sequence n-gram history of the owning memory, for set_input
    llama_memory_hybrid_idx::ple_history & get_ple_hist(llama_seq_id seq_id) const;

    // block-compressed sparse attention (qwen4exp QSA) over the cells of the indexer cache.
    // Blocks cut the position line, not the cell array, so no caller assumes a contiguous layout:
    //   cell_blk  I32 [n_kv, ns]           block each cell belongs to
    //   blk_cells I32 [ratio*n_blocks, ns] cells making up each block
    //   blk_pos   I32 [4*n_blocks*ns]      mrope position rows of each block's first token
    //   bias      F32 [n_kv, n_tokens/ns, ns] -inf where invisible, large where always visible
    // tail != nullptr selects the block pick layout: bias is 0 for a visible full block and -inf else, tail holds the cells of the incomplete block (padded with n_kv)
    void set_input_qsa(ggml_tensor * cell_blk, ggml_tensor * blk_cells, ggml_tensor * blk_pos,
                       ggml_tensor * bias, ggml_tensor * tail, const llama_ubatch * ubatch, uint32_t ratio,
                       bool blk_bias) const;

    // [TAG_QSA_KPOOL] pool size, 0 for the old path
    uint32_t get_kpool() const;

    uint32_t get_n_kpool    () const; // padded pool count of the ubatch sequences, the last pool is always unused
    uint32_t get_n_kpool_new() const; // pools to re-pool this ubatch, padded to a stable bound, never below 1

    kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const;

    //   pool_cells    I32 [n_pool]           global cell whose pooled slot holds each pool's key
    //   pool_idxs     I32 [kpool, n_pool]    stream local member cells, n_kv for the padded pools
    //   pool_mask     F16 [n_pool, n_tokens] 0 for a pool the token sees, -inf else
    //   tail_idxs     I32 [kpool - 1, n_tokens] cells of the token's incomplete pool up to itself, n_kv else
    //   new_pool_idxs I32 [kpool, n_new]     global member cells of the pools to re-pool
    //   new_pool_rep  I64 [n_new]            global cell to write each new pooled key into
    //   new_pool_pos  I32 [4*n_new]          M-RoPE position of each new pool's first member
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep, ggml_tensor * new_pool_pos,
                         const llama_ubatch * ubatch) const;

private:
    llama_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // [TAG_QSA_KPOOL] the idx cells of each ubatch: token s*n + i sits in cell idxs[s][i] of stream strm[s]
    const slot_info_vec_t sinfos_kpool;

    // null unless the model has an indexer and this is a batch context
    const llama_memory_context_ptr ctx_idx;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // [TAG_QSA_KPOOL] which pools of the layout this ubatch must re-pool, the layout itself belongs to the memory
    struct kpool_state;
    std::unique_ptr<kpool_state> kpool_st;

    // the ubatch kpool_st was built for, guards against reads before apply()
    size_t i_kpool = SIZE_MAX;

    bool kpool_track() const;
    void kpool_build_state(const llama_ubatch & ubatch);
    const kpool_state & kpool_cur() const;
};
