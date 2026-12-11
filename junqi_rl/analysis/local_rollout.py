"""CPU boards for testing the shared self-play and head-to-head loops without CUDA.

The rules engine owns each board. Only the acting player's public observation is
materialized. Weighted CDF sampling stays on CPU even with a Metal policy.
"""
from __future__ import annotations

import hashlib
import random

import numpy as np
import torch

from junqi_core.board import FLAT_TO_COMPACT, NUM_CELLS, NUM_ON_BOARD_CELLS
from junqi_core.observation import BOARD_SIZE, OBS_CHANNELS, ObservationBuilder
from junqi_core.rules import ShowMode
from junqi_core.setup import generate_random_setup
from junqi_core.state import Action, GameState
from junqi_rl.action_lut import FLAT_ACTION_DIM, batch_rotate_action_ids
from junqi_rl.env import action_id_to_src_dst, unrotate_compact_action_id


class LocalRollout:
    """GameState implementation of the known-only reference rollout interface."""

    backend = "cpu"

    def __init__(self, num_envs, *, show_mode=ShowMode.DARK, device_id=0, max_num_moves=4000,
                 include_global=False, identity_encoding="known_only", pool=None):
        if include_global or identity_encoding != "known_only":
            raise ValueError("Local rollout requires the spatial known-only policy")
        self.num_envs = num_envs
        self.show_mode = show_mode
        self.max_num_moves = max_num_moves
        self.builder = ObservationBuilder(identity_encoding=identity_encoding, include_global=False)
        self.boards = [None] * num_envs
        self.pool = pool
        self.spatial = np.zeros((num_envs, OBS_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
        self.globals = np.empty((num_envs, 0), dtype=np.float32)
        self.mask = np.empty((num_envs, FLAT_ACTION_DIM), dtype=bool)

    @property
    def state(self):
        return self

    def copy_to_host(self):
        return dict(piece_type_arr=np.stack([b.piece_type_arr for b in self.boards]),
                    move_counter=self.move_counter_torch().numpy(),
                    moves_since_last_combat=self.moves_since_last_combat_torch().numpy())

    def reset(self, seed_base=0, *, setups=None):
        self.reset_evaluation_lanes(range(self.num_envs), seed_base, setups=setups)

    def reset_evaluation_lanes(self, lanes, seed_base, *, setups=None):
        if setups is not None and len(setups) != len(lanes):
            raise ValueError("One setup per new game is required")
        for offset, lane in enumerate(lanes):
            setup = (generate_random_setup(random.Random(int(seed_base) + offset))
                     if setups is None else setups[offset])
            self.boards[lane] = GameState.new_game(setup, show_mode=self.show_mode)

    def setup_pool_hashes(self):
        return [hashlib.sha256(np.asarray(row, dtype=np.int8).tobytes()).hexdigest()
                for row in self.pool]

    def _from_pool(self, lanes, seed):
        from junqi_rl.training.game_progress import setup_pool_index
        setups = [self.pool[setup_pool_index(i, seed, len(self.pool))] for i in lanes]
        self.reset_evaluation_lanes(lanes, seed, setups=setups)

    def reset_from_setup_pool(self, seed):
        self._from_pool(range(self.num_envs), seed)

    def reset_terminated_device(self, seed):
        self._from_pool([i for i, board in enumerate(self.boards) if self.finished(board)], seed)

    def finished(self, board):
        return board.terminated or board.move_counter >= self.max_num_moves

    def terminated_torch(self):
        return torch.tensor([self.finished(b) for b in self.boards], dtype=torch.bool)

    def turn_torch(self):
        return torch.tensor([0 if self.finished(b) else b.turn.value for b in self.boards], dtype=torch.int8)

    def move_counter_torch(self):
        return torch.tensor([b.move_counter for b in self.boards])

    def moves_since_last_combat_torch(self):
        return torch.tensor([b.moves_since_last_combat for b in self.boards])

    def build_acting_seat_observation_torch(self, acting):
        for i, board in enumerate(self.boards):
            if not self.finished(board):
                self.builder.build_into(board, None, board.turn, self.spatial[i], self.globals[i])
        return torch.from_numpy(self.spatial), torch.from_numpy(self.globals)

    def legal_mask_canonical_torch_device(self, acting):
        self.mask.fill(False)
        for i, board in enumerate(self.boards):
            if self.finished(board):
                continue
            ids = board.legal_action_ids(board.turn)
            compact = (FLAT_TO_COMPACT[ids // NUM_CELLS] * NUM_ON_BOARD_CELLS
                       + FLAT_TO_COMPACT[ids % NUM_CELLS])
            self.mask[i, batch_rotate_action_ids(compact, board.turn)] = True
        return torch.from_numpy(self.mask)

    def step_device_torch(self, actions, acting):
        rewards = torch.zeros(self.num_envs)
        for i, board in enumerate(self.boards):
            if self.finished(board):
                continue
            seat = board.turn
            src, dst = action_id_to_src_dst(unrotate_compact_action_id(int(actions[i]), seat))
            board.step_inplace(Action(seat, src, dst))
            if board.terminated and not board.draw:
                rewards[i] = 1.0 if seat.team == board.winner_team else -1.0
        return dict(terminated=self.terminated_torch(), rewards=rewards,
                    winner_team=torch.tensor([b.winner_team if b.terminated and not b.draw else -1
                                              for b in self.boards]),
                    draw=torch.tensor([bool(b.draw or (not b.terminated and self.finished(b))) for b in self.boards]))

    def update_beliefs_device(self, result, acting):
        # known_only reads the public history directly from GameState.
        pass


class LocalEvaluationPolicy:
    """Run a frozen policy on the requested accelerator, sampling on the host."""

    def __init__(self, policy):
        self.policy = policy.eval()
        self.device = next(policy.parameters()).device
        self.uses_global_summary = policy.uses_global_summary
        self.identity_encoding = policy.identity_encoding
        self.rows = 0

    def eval(self):
        self.policy.eval()
        return self

    def __call__(self, spatial, global_, legal, *, actions):
        self.rows += len(spatial)
        out = self.policy(spatial.to(self.device), global_.to(self.device),
                          legal.to(self.device), actions=actions.to(self.device))
        return {"log_probs": out["log_probs"].cpu()}
