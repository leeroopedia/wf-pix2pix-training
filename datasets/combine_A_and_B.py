#!/usr/bin/env python3
"""Combine separate A and B image directories into paired (side-by-side) images.

This script creates paired training data for pix2pix by horizontally
concatenating corresponding images from two directories.

Usage:
    python datasets/combine_A_and_B.py --fold_A /path/to/A --fold_B /path/to/B --fold_AB /path/to/output
    python datasets/combine_A_and_B.py --fold_A /path/to/A --fold_B /path/to/B --fold_AB /path/to/output --no_multiprocessing
"""

import os
import numpy as np
import cv2
import argparse
from pathlib import Path
from multiprocessing import Pool


def image_write(path_A, path_B, path_AB):
    """Read images A and B, concatenate them horizontally, and write the result.

    Args:
        path_A: Path to image A.
        path_B: Path to image B.
        path_AB: Output path for concatenated image.
    """
    im_A = cv2.imread(str(path_A), 1)
    im_B = cv2.imread(str(path_B), 1)
    im_AB = np.concatenate([im_A, im_B], 1)
    cv2.imwrite(str(path_AB), im_AB)


def main():
    parser = argparse.ArgumentParser("create image pairs")
    parser.add_argument("--fold_A", dest="fold_A", help="input directory for image A", type=str, required=True)
    parser.add_argument("--fold_B", dest="fold_B", help="input directory for image B", type=str, required=True)
    parser.add_argument("--fold_AB", dest="fold_AB", help="output directory", type=str, required=True)
    parser.add_argument("--num_imgs", dest="num_imgs", help="number of images", type=int, default=1000000)
    parser.add_argument("--use_AB", dest="use_AB", help="if true: (0001_A, 0001_B) to (0001_AB)", action="store_true")
    parser.add_argument("--no_multiprocessing", dest="no_multiprocessing", help="single CPU execution instead of parallel", action="store_true", default=False)
    args = parser.parse_args()

    for arg in vars(args):
        print(f"[{arg}] = {getattr(args, arg)}")

    fold_A = Path(args.fold_A)
    fold_B = Path(args.fold_B)
    fold_AB = Path(args.fold_AB)

    splits = [p.name for p in fold_A.iterdir() if p.is_dir()]

    if not args.no_multiprocessing:
        pool = Pool()

    for sp in splits:
        img_fold_A = fold_A / sp
        img_fold_B = fold_B / sp
        img_list = [p.name for p in img_fold_A.iterdir() if p.is_file()]
        if args.use_AB:
            img_list = [img_path for img_path in img_list if "_A." in img_path]

        num_imgs = min(args.num_imgs, len(img_list))
        print(f"split = {sp}, use {num_imgs}/{len(img_list)} images")
        img_fold_AB = fold_AB / sp
        img_fold_AB.mkdir(parents=True, exist_ok=True)
        print(f"split = {sp}, number of images = {num_imgs}")

        for n in range(num_imgs):
            name_A = img_list[n]
            path_A = img_fold_A / name_A
            if args.use_AB:
                name_B = name_A.replace("_A.", "_B.")
            else:
                name_B = name_A
            path_B = img_fold_B / name_B
            if path_A.is_file() and path_B.is_file():
                name_AB = name_A
                if args.use_AB:
                    name_AB = name_AB.replace("_A.", ".")
                path_AB = img_fold_AB / name_AB
                if not args.no_multiprocessing:
                    pool.apply_async(image_write, args=(path_A, path_B, path_AB))
                else:
                    image_write(path_A, path_B, path_AB)

    if not args.no_multiprocessing:
        pool.close()
        pool.join()


if __name__ == "__main__":
    main()
