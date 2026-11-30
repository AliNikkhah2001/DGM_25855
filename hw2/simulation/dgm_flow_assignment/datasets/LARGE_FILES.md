# Large dataset files (not stored in git)

Git rejects / we deliberately omit objects **over 200 MiB**. Each omitted file has a sibling `*.PLACEHOLDER` recording size and a partial checksum.

| File | Approx size | How to obtain |
|------|-------------|---------------|
| `stl10_binary.tar.gz` | ~2.5 GiB | https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz |
| `stl10_binary/unlabeled_X.bin` | ~2.6 GiB | extract from the tarball above |
| `stl10_binary/test_X.bin` | ~211 MiB | extract from the tarball above |
| `*.part_*` shards | — | local split artifacts only; not needed if you download the official archive |

Smaller STL-10 files (`train_X.bin`, labels, etc.), MVTec tile data, checkpoints under 200 MiB, and VAE homework outputs **are** tracked (large binaries via Git LFS).
