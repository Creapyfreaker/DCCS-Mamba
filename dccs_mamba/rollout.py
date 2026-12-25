import math

import numpy as np
import torch
from torch.nn import functional as F

from .andh import STOP_OVERLAP, execute_action, teacher_target, trajectory_scores


RGB_MEAN = np.float32([60.134, 49.697, 40.746]).reshape(3, 1, 1)
RGB_STD = np.float32([29.99, 24.498, 22.046]).reshape(3, 1, 1)
ATTENTION_WEIGHT = 0.1


def encode_dialog(bert, tokenizer, routes, device):
    instructions = [route["instructions"] for route in routes]
    dialogs = [route["dialog"] for route in routes]
    tokens = tokenizer(instructions, padding=True, truncation=True, return_tensors="pt").to(device)
    language = bert(**tokens)
    context = language.pooler_output
    if dialogs != instructions:
        global_tokens = tokenizer(dialogs, padding=True, truncation=True, return_tensors="pt").to(device)
        context = bert(**global_tokens).pooler_output
    return language.last_hidden_state, tokens.attention_mask.bool(), context


def navigation_loss(prediction, target):
    x, y = prediction[:, :2].unbind(dim=1)
    y_safe = torch.where((x == 0) & (y == 0), torch.full_like(y, 1e-5), y)
    direction = (torch.atan2(x, y_safe) / (2 * math.pi)).remainder(1)
    target_direction = (torch.atan2(target[:, 0], target[:, 1]) / (2 * math.pi)).remainder(1)
    return (
        (prediction[:, :2] - target[:, :2]).square().sum(dim=1).mean()
        + F.mse_loss(direction, target_direction)
        + F.mse_loss(prediction[:, 2], target[:, 2])
        + F.mse_loss(prediction[:, 3], target[:, 3])
    )


def negative_nss(saliency, fixations):
    saliency = saliency.flatten(1)
    fixations = fixations.flatten(1)
    normalized = (saliency - saliency.mean(dim=1, keepdim=True)) / (saliency.std(dim=1, keepdim=True) + 1e-6)
    totals = fixations.sum(dim=1)
    scores = (normalized * fixations).sum(dim=1) / totals.clamp_min(1e-6)
    return -scores.sum() / (totals > 0).sum().clamp_min(1)


def rollout(policy, tokenizer, environment, routes, max_steps, iteration=0, follow_path=False):
    device = next(policy.parameters()).device
    language, language_mask, context = encode_dialog(policy.bert, tokenizer, routes, device)
    batch, _, width = language.shape
    visual_history = language.new_empty((batch, 0, width))
    heading_history = language.new_empty((batch, 0, width))
    corners = [route["gt_path_corners"][0] for route in routes]
    headings = [route["angle"] for route in routes]
    predictions = [
        {"instr_id": route["instr_id"], "path_corners": [(view, heading)], "actions": [], "progress": []}
        for route, view, heading in zip(routes, corners, headings)
    ]
    active = list(range(batch))
    losses = []

    for step in range(max_steps):
        active_routes = [routes[index] for index in active]
        active_corners = [corners[index] for index in active]
        images, fixations = environment.observe(active_routes, active_corners)
        images = np.ascontiguousarray(images[..., ::-1].transpose(0, 3, 1, 2), dtype=np.float32)
        images -= RGB_MEAN
        images /= RGB_STD
        heading_degrees = torch.tensor([headings[index] for index in active], dtype=torch.float32, device=device)
        visual, heading = policy.embed_observation(torch.from_numpy(images).to(device), heading_degrees, context)
        visual_history = torch.cat((visual_history, visual.unsqueeze(1)), dim=1)
        heading_history = torch.cat((heading_history, heading.unsqueeze(1)), dim=1)
        output, saliency, hcsr = policy(language, language_mask, visual_history, heading_history, iteration)

        if policy.training:
            targets = np.stack([
                teacher_target(route, view, follow_path) for route, view in zip(active_routes, active_corners)
            ])
            nav_loss = navigation_loss(output, torch.from_numpy(targets).to(device))
            att_loss = negative_nss(saliency, torch.from_numpy(np.stack(fixations)).to(device))
            losses.append(nav_loss + ATTENTION_WEIGHT * att_loss + hcsr)

        raw = output.detach().cpu().numpy()
        actions = raw.copy()
        actions[:, :2] /= np.maximum(np.abs(actions[:, :2]).max(axis=1, keepdims=True), 1)
        actions[:, 2:] = actions[:, 2:].clip(0, 1)
        executed = targets if policy.training and follow_path else actions
        remaining, next_active = [], []
        for row, index in enumerate(active):
            trajectory = predictions[index]
            trajectory["actions"].append([actions[row, :2], float(actions[row, 2])])
            trajectory["progress"].append(float(raw[row, 3]))
            if executed[row, 3] > STOP_OVERLAP or step + 1 == max_steps:
                continue
            view, heading = execute_action(
                routes[index], corners[index], headings[index], executed[row, :2], float(executed[row, 2]),
            )
            corners[index], headings[index] = view, heading
            trajectory["path_corners"].append((view, heading))
            remaining.append(row)
            next_active.append(index)

        if not next_active:
            break
        if len(next_active) < len(active):
            keep = torch.tensor(remaining, device=device)
            language, language_mask, context = language[keep], language_mask[keep], context[keep]
            visual_history, heading_history = visual_history[keep], heading_history[keep]
        active = next_active

    return predictions, torch.stack(losses).mean() if policy.training else None


@torch.inference_mode()
def evaluate(policy, tokenizer, environment, batch_size, max_steps, has_labels=True):
    policy.eval()
    scores, submissions = [], {}
    for routes in environment.batches(batch_size):
        predictions, _ = rollout(policy, tokenizer, environment, routes, max_steps)
        if has_labels:
            scores.extend(
                trajectory_scores(route, result["path_corners"]) for route, result in zip(routes, predictions)
            )
        else:
            submissions.update((result["instr_id"], result) for result in predictions)
    if not has_labels:
        return submissions
    return dict(zip(("spl", "sr", "gp"), np.mean(scores, axis=0).tolist()))
