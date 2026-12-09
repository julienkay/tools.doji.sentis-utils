# RadixTopK

`RadixTopK.Apply(model)` (or `ModelFile.UseRadixTopK`, `ModelOptimizations.RadixTopK`) replaces each TopK layer with `RadixTopK`, a TopK that runs in parallel on the GPU. The output is the same as Inference Engine's TopK.

## The problem

Inference Engine's GPU TopK (`SortingOps.compute`) runs one thread per row. That thread reads the row and keeps the top k values in a sorted list with insertion: O(n k) steps in one thread, and the rest of the GPU waits. With few rows, a long row and a large k, this is extremely slow.

Example: the DaD keypoint detector of LoMa (tools.doji.vismatch) takes the 2048 best positions of a score map of 1024 x 752 = 770048 values. On an RTX 3060 (Direct3D 11, Unity 6000.6.4f1, Inference Engine 2.6.1), that one TopK took 2635 ms of the 2760 ms of the whole detector. A two-stage TopK built from Inference Engine's TopK (TopK per chunk, then TopK of the candidates) was not faster (2962 to 4191 ms): each thread still sorts in series. The CPU backend took 18 ms, including the readback.

## The fix

One thread group (256 threads) per row:

1. **Keys.** Each element gets a 64-bit key. The high word orders the values: the float bits, flipped so that the unsigned order is the float order (+0 and -0 equal), inverted for `largest = false`. Int values flip the sign bit. The low word is `n - 1 - index`, so among equal values the lower index has the larger key. All keys in a row are different, and the order of the keys is the output order of Inference Engine's TopK.
2. **Radix select.** Over 8-bit digits, from the highest: count the keys of the current block per digit in a groupshared histogram (8 copies, against atomic contention when many values are equal, such as the zeros of a score map), then keep the digit where the k-th largest key falls. Stop when all keys of the chosen digit are needed. Distinct values usually stop after 2 or 3 passes; the low-word digits run only when values are equal at the k-th place.
3. **Compact.** The keys above the block and in the block are exactly k. An atomic counter gives each one a slot.
4. **Sort.** With k at most 2048, the k keys go to groupshared memory (16 KB with their indices), and a bitonic sort orders them. Above 2048, they go to a scratch buffer of a power-of-two size per row, and `TopKBitonicStep` sorts them with one dispatch per step; `TopKWrite` writes the output.
5. **Write.** The value is read again from the input at the index, so it is bit-exact.

Rows longer than 65535 groups are dispatched as GroupsX x GroupsY.

LoMa detector on the same machine: 145 ms instead of 2765 ms, with the same keypoints; the RadixTopK layer took 4.9 ms (timed alone with a GPU sync).

## Similar to

- PyTorch `torch.topk` on CUDA: radix select (`gatherTopK`), then a sort of the k results.
- RAFT/cuVS `select_k` radix variant; the per-row bitonic sort of FAISS block select.

## Limits

- One thread group per row. A single long row uses one GPU core (SM); a multi-group radix select per row would use the whole GPU. Not needed so far.
- Rows shorter than `RadixTopK.MinLength` (256) run Inference Engine's TopK: there, one thread per row is fine and keeps many rows in parallel.
- The CPU backend runs Inference Engine's TopK.
- NaN: positive NaN sorts as the largest value, negative NaN as the smallest. Inference Engine's comparison skips NaN.
- `sorted = false` still sorts, as Inference Engine does.
- Direct3D 11 does not bind one buffer to two UAV slots of a dispatch: the kernel always gets its own scratch buffer, of one element when the sort is in groupshared memory.

## Used by

tools.doji.vismatch: the LoMa keypoint detector (DaD).
