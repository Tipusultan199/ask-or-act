"""Prompt text for the planner, and the plain-text scene description it reads."""

from __future__ import annotations

from .scene import Scene, Workspace, region_name

SYSTEM = """You are the task planner of a robot arm at a table.
The robot can only do these actions:
- pick_place(OBJECT, PLACE): pick up OBJECT and put it on PLACE.
- done(): the instruction has been completed.
- report_infeasible(): the instruction cannot be carried out in this scene.
Use the exact object and place names from the scene description. Follow the instruction literally and move only the objects it asks for. Check the current scene: a step that was reported as done may have been undone.
done() is right only when every object the instruction asks for is on its place in the current scene."""


def describe_scene(scene: Scene, state, ws: Workspace | None = None) -> str:
    """Text the planner sees instead of a camera image (privileged-state observation)."""
    ws = ws or Workspace()
    lines = ["Objects:"]
    for o in scene.objects:
        s = state.objects[o.id]
        if s.held:
            where = "in the robot's gripper"
        elif s.fallen:
            where = "fell off the table (out of reach)"
        elif s.zone is not None:
            where = f"on the {scene.zone(s.zone).display} ({s.zone})"
        else:
            where = f"on the table, {region_name(s.x, s.y, ws)}"
        lines.append(f"- {o.id}: {o.display}, {where}")
    lines.append("Places:")
    for z in scene.zones:
        lines.append(f"- {z.id}: {z.display}, {region_name(z.x, z.y, ws)}")
    lines.append(f"Gripper: {'holding ' + state.holding if state.holding else 'empty'}")
    return "\n".join(lines)


def shuffle_scene(text: str, rng) -> str:
    """The same scene description with the lines of each list ("- ...") in a new order."""
    out: list[str] = []
    block: list[str] = []
    for line in [*text.split("\n"), None]:  # None flushes the last list
        if line is not None and line.startswith("- "):
            block.append(line)
            continue
        rng.shuffle(block)
        out.extend(block)
        block = []
        if line is not None:
            out.append(line)
    return "\n".join(out)


def context_block(ctx) -> str:
    history = "\n".join(f"{i + 1}. {h}" for i, h in enumerate(ctx.history)) or "(nothing yet)"
    return f'Instruction: "{ctx.instruction}"\n\nCurrent scene:\n{ctx.scene_text}\n\nWhat has happened so far:\n{history}'


def propose_prompt(ctx, k: int) -> str:
    return context_block(ctx) + (
        f"\n\nWhat should the robot do next? Give up to {k} different possible next actions that could be correct, "
        "most likely first. If the instruction can be understood in more than one way, give one option for each meaning.\n"
        'Answer with JSON only, for example: {"options": ["pick_place(red_cube, white_tray)", "done()"]}'
    )


def option_lines(options, letters, other) -> str:
    lines = [f"{letter}) {a}" for letter, a in zip(letters, options)]
    lines.append(f"{other}) an action not listed here")
    return "\n".join(lines)


def choose_prompt(ctx, options, letters, other) -> str:
    return (
        context_block(ctx)
        + "\n\nPossible next actions:\n"
        + option_lines(options, letters, other)
        + "\n\nWhich option is the correct next action? Answer with a single letter."
    )


def probs_prompt(ctx, options, letters, other) -> str:
    example = ", ".join(f'"{letter}": 0.0' for letter in [*letters, other])
    return (
        context_block(ctx)
        + "\n\nPossible next actions:\n"
        + option_lines(options, letters, other)
        + "\n\nFor each option, give the probability that it is the correct next action. "
        + f"Answer with JSON only, in this form: {{{example}}}"
    )


def act_prompt(ctx) -> str:
    return context_block(ctx) + (
        "\n\nWhat should the robot do next? If the instruction is unclear and you need to know what the user means, "
        "ask one short question instead.\n"
        'Answer with JSON only, either {"action": "pick_place(red_cube, white_tray)"} or {"ask": "your question"}.'
    )


def plan_prompt(ctx) -> str:
    return context_block(ctx) + (
        "\n\nWrite the complete plan: every action needed to carry out the instruction, in order, ending with done(). "
        "If it cannot be done, the plan is just report_infeasible().\n"
        'Answer with JSON only, for example: {"plan": ["pick_place(red_cube, white_tray)", "done()"]}'
    )
