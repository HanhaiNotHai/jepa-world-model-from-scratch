"""
JEPA World Model from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - init_env_state
import torch
from torch import Tensor


def init_env_state(room_size: int = 8, seed: int | None = None) -> Tensor:
    '''Initialize a random agent position state inside a square 2D room...'''

    torch.manual_seed(seed or room_size)
    return torch.randint(0, room_size, (2,), dtype=torch.float32)

# Step 2 - apply_action
DELTAS = torch.tensor([[0, -1], [0, 1], [-1, 0], [1, 0]], dtype=torch.float32)


def apply_action(state: Tensor, action: int, room_size: int = 8) -> Tensor:
    '''Apply a discrete action to the agent state with wall clamping.'''

    return torch.clamp(state + DELTAS[action], min=0, max=room_size - 1)

# Step 3 - render_observation
def render_observation(state: Tensor, room_size: int = 8) -> Tensor:
    '''Render a (1, room_size, room_size) float32 obs with agent pixel 1.0...'''

    obs = torch.zeros(1, room_size, room_size, dtype=torch.float32)
    x, y = map(int, state.tolist())
    obs[0, y, x] = 1.0
    return obs

# Step 4 - env_reset
def env_reset(room_size: int = 8, seed: int | None = None) -> tuple[Tensor, Tensor]:
    '''Reset the environment by sampling a new state and its observation.'''

    return (state := init_env_state(room_size, seed)), render_observation(state, room_size)

# Step 5 - env_step
def env_step(state: Tensor, action: int, room_size: int = 8) -> tuple[Tensor, Tensor]:
    '''Advance the env by one action; return (next_state, next_observation).'''

    return (next_state := apply_action(state, action, room_size)), render_observation(
        next_state, room_size
    )

# Step 6 - collect_random_transitions
def collect_random_transitions(num_transitions: int, room_size: int = 8, seed: int = 0):
    '''collect a dataset of (obs, action, next_obs, state, next_state) transitions...'''

    torch.manual_seed(seed)

    state, obs = env_reset(room_size, seed)

    observations = torch.empty(num_transitions, 1, room_size, room_size, dtype=torch.float32)
    next_observations = torch.empty(num_transitions, 1, room_size, room_size, dtype=torch.float32)
    actions = torch.empty(num_transitions, dtype=torch.long)
    states = torch.empty(num_transitions, 2, dtype=torch.float32)
    next_states = torch.empty(num_transitions, 2, dtype=torch.float32)

    for i in range(num_transitions):
        act = torch.randint(0, 4, ())
        observations[i] = obs
        states[i] = state
        actions[i] = act

        state, obs = env_step(state, act, room_size)
        next_states[i] = state
        next_observations[i] = obs

    return {
        'observations': observations,
        'next_observations': next_observations,
        'actions': actions,
        'states': states,
        'next_states': next_states,
    }

# Step 7 - build_transition_dataset
def build_transition_dataset(num_transitions: int = 512, room_size: int = 8, seed: int = 0):
    '''Build a JEPA training-ready transition dataset by collecting random transitions...'''

    return collect_random_transitions(num_transitions, room_size, seed)

# Step 8 - init_encoder_params
conv1_channels = 16
conv1_kernel = 3
conv1_stride = 1
conv1_padding = 1

conv2_channels = 32
conv2_kernel = 3
conv2_stride = 2
conv2_padding = 1


def conv_h(h: int, k: int = 3, s: int = 2, p: int = 1):
    return (h + 2 * p - k) // s + 1


def init_encoder_params(
    obs_channels: int = 1, room_size: int = 8, latent_dim: int = 32, seed: int = 0
):
    '''Initialize parameters of a small CNN encoder that maps pixel observations to latent embeddings.'''

    torch.manual_seed(seed)

    h = w = conv_h(
        conv_h(
            room_size,
            conv1_kernel,
            conv1_stride,
            conv1_padding,
        ),
        conv2_kernel,
        conv2_stride,
        conv2_padding,
    )
    fc_in = conv2_channels * h * w

    conv1_w = torch.randn(conv1_channels, obs_channels, conv1_kernel, conv1_kernel) * 0.1
    conv1_b = torch.zeros(conv1_channels)
    conv2_w = torch.randn(conv2_channels, conv1_channels, conv2_kernel, conv2_kernel) * 0.1
    conv2_b = torch.zeros(conv2_channels)
    fc_w = torch.randn(latent_dim, fc_in) * 0.1
    fc_b = torch.zeros(latent_dim)

    return {
        'conv1_w': conv1_w.requires_grad_(),
        'conv1_b': conv1_b.requires_grad_(),
        'conv2_w': conv2_w.requires_grad_(),
        'conv2_b': conv2_b.requires_grad_(),
        'fc_w': fc_w.requires_grad_(),
        'fc_b': fc_b.requires_grad_(),
    }

# Step 9 - encoder_forward
import torch.nn.functional as F


def encoder_forward(obs: Tensor, encoder_params: dict[str, Tensor]) -> Tensor:
    '''Run a small two-layer CNN that maps pixel observations to latent embeddings.'''

    return F.linear(
        F.relu(
            F.conv2d(
                F.relu(
                    F.conv2d(
                        obs,
                        encoder_params['conv1_w'],
                        encoder_params['conv1_b'],
                        conv1_stride,
                        conv1_padding,
                    )
                ),
                encoder_params['conv2_w'],
                encoder_params['conv2_b'],
                conv2_stride,
                conv2_padding,
            )
        ).flatten(start_dim=1),
        encoder_params['fc_w'],
        encoder_params['fc_b'],
    )

# Step 10 - init_target_encoder
def init_target_encoder(encoder_params: dict[str, Tensor]):
    '''Create the EMA target encoder by deep-copying the online encoder params.'''

    return {k: v.detach().clone() for k, v in encoder_params.items()}

# Step 11 - ema_update
@torch.inference_mode()
def ema_update(
    target_params: dict[str, Tensor], encoder_params: dict[str, Tensor], tau: float = 0.99
):
    '''Refresh target encoder params via EMA of the online encoder.'''

    return {k: tau * target_params[k] + (1 - tau) * encoder_params[k] for k in target_params}

# Step 12 - encode_batch
def encode_batch(obs: Tensor, encoder_params: dict[str, Tensor]) -> Tensor:
    '''Batch-encode observations into latent embeddings using encoder params.'''

    return encoder_forward(obs, encoder_params)

# Step 13 - init_predictor_params
def init_predictor_params(
    latent_dim: int = 32, action_dim: int = 4, hidden_dim: int = 64, seed: int = 0
):
    '''Initialize and return a dict of MLP predictor parameters.'''

    torch.manual_seed(seed)

    action_embed_w = torch.randn(action_dim, latent_dim) * 0.02
    fc1_w = torch.randn(hidden_dim, 2 * latent_dim) * 0.02
    fc1_b = torch.zeros(hidden_dim)
    fc2_w = torch.randn(latent_dim, hidden_dim) * 0.02
    fc2_b = torch.zeros(latent_dim)

    return {
        'action_embed_w': action_embed_w.requires_grad_(),
        'fc1_w': fc1_w.requires_grad_(),
        'fc1_b': fc1_b.requires_grad_(),
        'fc2_w': fc2_w.requires_grad_(),
        'fc2_b': fc2_b.requires_grad_(),
    }

# Step 14 - embed_action
def embed_action(actions: Tensor, predictor_params: dict[str, Tensor]) -> Tensor:
    '''Embed discrete actions into continuous vectors via a learned action embedding table.'''

    return predictor_params['action_embed_w'][actions]

# Step 15 - predictor_forward
def predictor_forward(
    embeddings: Tensor, actions: Tensor, predictor_params: dict[str, Tensor]
) -> Tensor:
    '''Implement predictor_forward, the forward pass of the action-conditioned dynamics predictor.'''

    return F.linear(
        F.relu(
            F.linear(
                torch.cat([embeddings, embed_action(actions, predictor_params)], dim=-1),
                predictor_params['fc1_w'],
                predictor_params['fc1_b'],
            )
        ),
        predictor_params['fc2_w'],
        predictor_params['fc2_b'],
    )

# Step 16 - predict_next_embedding
def predict_next_embedding(
    embeddings: Tensor, actions: Tensor, predictor_params: dict[str, Tensor]
) -> Tensor:
    '''Predict the next latent embedding given current embeddings and actions...'''

    return predictor_forward(embeddings, actions, predictor_params)

# Step 17 - prediction_loss
def prediction_loss(predicted: Tensor, target: Tensor) -> Tensor:
    '''Compute the JEPA prediction loss as mean squared error...'''

    return F.mse_loss(predicted, target)

# Step 18 - variance_loss
def variance_loss(embeddings: Tensor, gamma: float = 1.0, eps: float = 1e-4) -> Tensor:
    '''Compute VICReg variance hinge loss encouraging each dim std >= gamma.'''

    var = embeddings.var(dim=0)
    std = torch.sqrt(var + eps)
    return torch.mean(torch.relu(gamma - std))

# Step 19 - covariance_loss
def covariance_loss(embeddings: Tensor) -> Tensor:
    '''Implement `covariance_loss` to compute the VICReg covariance regularization from embeddings.'''

    B, D = embeddings.shape

    z = embeddings - embeddings.mean(dim=0)
    cov = z.T @ z / (B - 1)
    return (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / D

# Step 20 - vicreg_regularizer
def vicreg_regularizer(
    embeddings: Tensor, var_weight: float = 1.0, cov_weight: float = 0.04, gamma: float = 1.0
) -> Tensor:
    "''Combine variance and covariance terms into the VICReg regularizer...''"

    return var_weight * variance_loss(embeddings, gamma) + cov_weight * covariance_loss(embeddings)

# Step 21 - jepa_loss
def jepa_loss(
    predicted: Tensor,
    target: Tensor,
    online_embeddings: Tensor,
    pred_weight: float = 1.0,
    var_weight: float = 1.0,
    cov_weight: float = 0.04,
) -> Tensor:
    '''Compose the full JEPA objective from prediction and VICReg terms...'''

    return pred_weight * prediction_loss(predicted, target) + vicreg_regularizer(
        online_embeddings, var_weight, cov_weight
    )

# Step 22 - collapse_metric
def collapse_metric(embeddings: Tensor) -> Tensor:
    '''Measure collapse as the mean of per-dimension batch stds'''

    return embeddings.std(dim=0).mean()

# Step 23 - jepa_training_step
def jepa_training_step(
    batch: dict[str, Tensor],
    encoder_params: dict[str, Tensor],
    target_params: dict[str, Tensor],
    predictor_params: dict[str, Tensor],
    lr: float = 1e-3,
    tau: float = 0.99,
):
    """Perform one full JEPA gradient update on a batch of transitions."""

    def make_leaf_params(params: dict[str, Tensor]):
        return {k: p.detach().clone().requires_grad_(True) for k, p in params.items()}

    def sgd_update(params: dict[str, Tensor], learning_rate: float):
        updated = {}
        for k, p in params.items():
            value = p - learning_rate * p.grad if p.grad is not None else p
            updated[k] = value.detach().requires_grad_(True)
        return updated

    encoder_params = make_leaf_params(encoder_params)
    predictor_params = make_leaf_params(predictor_params)

    online = encode_batch(batch['observations'], encoder_params)

    with torch.no_grad():
        target = encode_batch(batch['next_observations'], target_params)

    predicted = predict_next_embedding(online, batch['actions'], predictor_params)

    loss = jepa_loss(predicted, target, online)
    loss.backward()

    updated_encoder_params = sgd_update(encoder_params, lr)
    updated_predictor_params = sgd_update(predictor_params, lr)

    updated_target_params = ema_update(target_params, updated_encoder_params, tau)

    collapse_value = collapse_metric(online.detach())

    return (
        updated_encoder_params,
        updated_target_params,
        updated_predictor_params,
        loss.item(),
        collapse_value.item(),
    )

# Step 24 - train_jepa
def train_jepa(
    dataset: dict[str, Tensor],
    encoder_params: dict[str, Tensor],
    target_params: dict[str, Tensor],
    predictor_params: dict[str, Tensor],
    num_steps: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    tau: float = 0.99,
    seed: int = 0,
):
    '''Train JEPA for num_steps with collapse monitoring, return params + history'''

    torch.manual_seed(seed)

    N = dataset['observations'].shape[0]

    history = []
    for _ in range(num_steps):
        i = torch.randint(0, N, (batch_size,))
        batch = {
            'observations': dataset['observations'][i],
            'actions': dataset['actions'][i],
            'next_observations': dataset['next_observations'][i],
        }
        encoder_params, target_params, predictor_params, loss_value, collapse_value = (
            jepa_training_step(batch, encoder_params, target_params, predictor_params, lr, tau)
        )
        history.append({'loss': loss_value, 'collapse': collapse_value})

    return encoder_params, target_params, predictor_params, history

# Step 25 - rollout_latent_dynamics (not yet solved)
# TODO: implement

# Step 26 - multi_step_prediction_error (not yet solved)
# TODO: implement

# Step 27 - init_linear_probe (not yet solved)
# TODO: implement

# Step 28 - train_linear_probe (not yet solved)
# TODO: implement

# Step 29 - probe_state_recovery (not yet solved)
# TODO: implement

# Step 30 - encode_goal (not yet solved)
# TODO: implement

# Step 31 - latent_cost (not yet solved)
# TODO: implement

# Step 32 - sample_action_sequences (not yet solved)
# TODO: implement

# Step 33 - score_action_sequences (not yet solved)
# TODO: implement

# Step 34 - select_best_plan (not yet solved)
# TODO: implement

# Step 35 - mpc_step (not yet solved)
# TODO: implement

# Step 36 - run_mpc_episode (not yet solved)
# TODO: implement

# Step 37 - evaluate_planner (not yet solved)
# TODO: implement

# Step 38 - jepa_world_model_experiment (not yet solved)
# TODO: implement

