import os
import torch
import yaml
import lzma
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from omegaconf import OmegaConf
from hydra.utils import instantiate

from navsim.common.dataloader import MetricCacheLoader, SceneLoader
from navsim.common.dataclasses import SensorConfig, Scene, Trajectory
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


class PDM_Reward:
    """
    A class that encapsulates the RL PDM reward calculation for given token.
    Supports fallback to Waymo GT trajectory ADE reward when metric_cache_path is unavailable.
    """
    def __init__(self, metric_cache_path):
        """
        Initialize the reward calculator with the given configuration.

        :param metric_cache_path: Path to the metric cache.
        """
        self.metric_cache_path = Path(metric_cache_path)
        self.use_waymo_fallback = not self.metric_cache_path.exists()

        if not self.use_waymo_fallback:
            self.metric_cache_loader = MetricCacheLoader(self.metric_cache_path)
            self.future_sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
            self.simulator = PDMSimulator(self.future_sampling)
            self.scorer = PDMScorer(self.future_sampling)
        else:
            print(f"[PDM_Reward] {self.metric_cache_path} not found. Using Waymo GT trajectory ADE reward.")

    def rl_pdm_score(self, trajectory, token, gt_trajectory=None):
        """
        Compute the rl reward for a given token.
        Uses Waymo GT trajectory ADE if metric_cache is not available.

        :param trajectory: model output.
        :param token: The scene token.
        :param gt_trajectory: Ground truth trajectory tensor/array (optional, used in Waymo fallback).
        """
        if self.use_waymo_fallback:
            if gt_trajectory is None:
                return 0.0
            try:
                pred_poses = trajectory.poses[:, :2] if hasattr(trajectory, "poses") else np.asarray(trajectory)[:, :2]
                gt_poses = gt_trajectory.detach().cpu().numpy() if hasattr(gt_trajectory, "detach") else np.asarray(gt_trajectory)
                if gt_poses.ndim == 3:
                    gt_poses = gt_poses[0]
                gt_poses = gt_poses[:, :2]

                min_len = min(len(pred_poses), len(gt_poses))
                ade = np.linalg.norm(pred_poses[:min_len] - gt_poses[:min_len], axis=-1).mean()
                return float(np.exp(-0.2 * ade))
            except Exception as e:
                print(f"Waymo reward calculation failed: {e}")
                return 0.0

        metric_cache_path = self.metric_cache_loader.metric_cache_paths[token]
        with lzma.open(metric_cache_path, "rb") as f:
            metric_cache = pickle.load(f)

        try:
            # Compute the pdm score
            result = pdm_score(
                metric_cache=metric_cache,
                model_trajectory=trajectory,
                future_sampling=self.future_sampling,
                simulator=self.simulator,
                scorer=self.scorer,
            )

            final_reward = result.score

            return final_reward

        except Exception as e:
            print(f"Reward calculation failed: {e}")

            return 0.0