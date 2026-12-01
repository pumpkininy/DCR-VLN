#!/usr/bin/env python3
"""Evaluate V1-FB on R2R with a single GPU."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from checkpoint_io import load_navigator_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True, help="Directory from prepare_eval.py")
    parser.add_argument("--data-root", type=Path, required=True, help="Directory containing R2R/")
    parser.add_argument("--bert-config", type=Path, required=True, help="Original BERT base config.json or its parent directory")
    parser.add_argument("--weights", type=Path, required=True, help="Navigator-only V1-FB inference weights")
    parser.add_argument("--seed", type=int, help="Evaluation seed; defaults to the weight metadata or zero")
    parser.add_argument("--split", choices=("val_unseen", "val_seen"), default="val_unseen")
    parser.add_argument("--smoke", action="store_true", help="Run one batch and count predictions only")
    parser.add_argument("--output", type=Path, help="Optional JSON metrics output")
    args = parser.parse_args()
    source = args.work_dir / "map_nav_src"
    root = args.data_root / "R2R"
    features = root / "features"
    if args.bert_config.is_dir():
        args.bert_config = args.bert_config / "config.json"
    required = [
        args.work_dir / ".gridmm_v1fb_eval", args.weights, args.bert_config,
        root / "connectivity" / "scans.txt",
        root / "annotations" / f"R2R_{args.split}_enc.json",
        *(features / name for name in ("pth_vit_base_patch16_224_imagenet.hdf5",
                                       "depth.hdf5", "clip_p32.hdf5", "viewpoint_info.json")),
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        parser.error("Missing input files:\n" + "\n".join(missing))

    import torch
    sys.path.insert(0, str(source.resolve()))
    from models.model import VLNBert
    from r2r.agent import GMapNavAgent
    from r2r.agent_base import BaseAgent
    from r2r.data_utils import construct_instrs
    from r2r.env import R2RNavBatch
    from utils.data import ImageFeaturesDB
    from utils.misc import set_random_seed

    if not torch.cuda.is_available():
        parser.error("R2R navigation requires a CUDA GPU")
    weights, stored_seed = load_navigator_weights(args.weights)
    seed = stored_seed if args.seed is None else args.seed
    options = SimpleNamespace(
        tokenizer="bert", bert_ckpt_file=None, bert_config=str(args.bert_config.resolve()),
        image_feat_size=768, angle_feat_size=4, obj_feat_size=0,
        num_l_layers=9, num_pano_layers=2, num_x_layers=4,
        enc_full_graph=True, graph_sprels=True, fusion="dynamic", act_visited_nodes=False,
        fix_lang_embedding=False, fix_pano_embedding=False, fix_local_branch=False,
        feat_dropout=0.4, max_action_len=15, detailed_output=False,
    )
    set_random_seed(seed)
    model = VLNBert(options)
    model.load_state_dict(weights, strict=True)
    del weights
    model.cuda().eval()

    # Follow the original three rank data partitions and four-item batches.
    # One process evaluates their input batches in order.
    predictions = []
    for rank in range(1 if args.smoke else 3):
        set_random_seed(seed + rank)
        feature_db = ImageFeaturesDB(str(features), options.image_feat_size, False)
        instructions = construct_instrs(str(root / "annotations"), "r2r", [args.split],
                                        tokenizer="bert", max_instr_len=200)
        env = R2RNavBatch(
            feature_db, instructions, str(root / "connectivity"), batch_size=4,
            angle_feat_size=options.angle_feat_size, seed=seed + rank, name=args.split,
            sel_data_idxs=(rank, 3), semantic_map_dir=str(features),
        )
        # Construct the same rollout agent without initializing a training optimizer or critic.
        agent = GMapNavAgent.__new__(GMapNavAgent)
        BaseAgent.__init__(agent, env)
        agent.args = options
        agent.vln_bert = model
        agent.scanvp_cands = {}
        agent.feedback = "argmax"
        with torch.no_grad():
            BaseAgent.test(agent, iters=1 if args.smoke else None)
        predictions.extend(agent.get_results())

    if args.smoke:
        if len(predictions) != 4:
            raise RuntimeError(f"Expected four smoke-test predictions, got {len(predictions)}")
        print(f"SMOKE_OK seed={seed} split={args.split} predictions={len(predictions)}")
        return

    predicted_ids = [item["instr_id"] for item in predictions]
    if len(set(predicted_ids)) != len(predictions) or set(predicted_ids) != set(env.gt_trajs):
        raise RuntimeError("Prediction coverage differs from the selected R2R validation split")
    summary, _ = env.eval_metrics(predictions)
    names = {"NE": "nav_error", "SR": "sr", "SPL": "spl",
             "nDTW": "nDTW", "SDTW": "SDTW", "CLS": "CLS"}
    metrics = {metric: float(summary[key]) for metric, key in names.items()}
    result = {
        "seed": seed,
        "split": args.split,
        "prediction_count": len(predictions),
        "metrics": metrics,
    }
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
