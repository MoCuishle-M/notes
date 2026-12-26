"""Count Qwen4-35B image positions for one sample, using resized HxW or a batch."""

import argparse


def count_images(sizes, other_tokens=0):
    """sizes: (height, width) after resize. other_tokens excludes image pads and delimiters."""
    if other_tokens < 0:
        raise ValueError("other_tokens must be nonnegative")
    segments = []
    for height, width in sizes:
        if min(height, width) <= 0 or height % 32 or width % 32:
            raise ValueError("Use positive resized dimensions divisible by 32")
        segments.append((height // 16) * (width // 16))

    patches = sum(segments)
    image_pads = patches // 4
    delimiters = 2 * len(segments)
    valid_length = other_tokens + image_pads + delimiters
    return {
        "vit_segments": segments,
        "vit_length": patches,
        "image_pads": image_pads,
        "vision_delimiters": delimiters,
        "llm_valid_length": valid_length,
        "llm_padded_length": ((valid_length + 7) // 8) * 8,
    }


def from_batch(batch):
    """Read a single un-packed image sample from the Qwen4-35B collator."""
    ids = batch["input_ids"]
    if ids.shape[0] != 1:
        raise ValueError("Expected one sample per batch")
    valid_ids = ids[0][batch["attention_mask"][0].bool()]
    if (valid_ids == 248057).any():
        raise ValueError("This helper handles images only")
    grids = batch["image_grid_thw"].tolist()
    if any(t != 1 for t, _, _ in grids):
        raise ValueError("Expected image grids with T=1")
    sizes = [(h * 16, w * 16) for _, h, w in grids]
    pads = (valid_ids == 248056).sum().item()
    other_tokens = valid_ids.numel() - pads - 2 * len(grids)
    result = count_images(sizes, other_tokens)
    if pads != result["image_pads"]:
        raise ValueError("Image pad count differs from the grid. Check truncation.")
    result["llm_padded_length"] = ids.shape[1]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sizes", nargs="+", help="Resized HxW for each image")
    parser.add_argument("--other-tokens", type=int, required=True,
                        help="Token count excluding image pads and both delimiters per image")
    args = parser.parse_args()
    sizes = [tuple(map(int, size.lower().split("x"))) for size in args.sizes]
    for key, value in count_images(sizes, args.other_tokens).items():
        print(f"{key}: {value}")
