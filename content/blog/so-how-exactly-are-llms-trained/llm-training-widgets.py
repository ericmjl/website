# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy",
#     "plotly",
# ]
# ///
"""Small illustrative widgets for the post "So how exactly are LLMs trained?".

Every number in this notebook is made up to illustrate an idea from the post.
None of it is real model output or real training data.
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def imports():
    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go

    return go, mo, np


@app.cell(hide_code=True)
def next_token_controls(mo):
    temperature = mo.ui.slider(
        start=0.1,
        stop=2.0,
        step=0.1,
        value=1.0,
        label="Temperature",
        show_value=True,
    )
    resample = mo.ui.button(label="Sample ten more tokens", value=0, on_click=lambda count: count + 1)
    mo.hstack([temperature, resample], justify="start", gap=2, wrap=True)
    return resample, temperature


@app.cell(hide_code=True)
def next_token_chart(go, mo, np, resample, temperature):
    def next_token_probabilities(logits, temp):
        """Turn made-up scores into probabilities at a given temperature."""
        scaled = np.asarray(logits) / temp
        weights = np.exp(scaled - scaled.max())
        return weights / weights.sum()

    def sample_tokens(tokens, probs, count, seed):
        """Draw tokens at random, in proportion to their probabilities."""
        generator = np.random.default_rng(seed)
        return list(generator.choice(tokens, size=count, p=probs))

    candidate_tokens = ["mat", "floor", "sofa", "rug", "roof", "keyboard", "moon"]
    candidate_scores = [3.0, 2.2, 1.8, 1.5, 0.6, 0.2, -1.5]
    token_probs = next_token_probabilities(candidate_scores, temperature.value)
    sampled = sample_tokens(candidate_tokens, token_probs, 10, 2026 + resample.value)

    token_figure = go.Figure(
        go.Bar(
            x=candidate_tokens,
            y=token_probs,
            marker_color="#4c78a8",
            hovertemplate="%{x}: %{y:.1%}<extra></extra>",
        )
    )
    token_figure.update_layout(
        title='Next token after "The cat sat on the"',
        yaxis_title="Probability",
        yaxis_tickformat=".0%",
        yaxis_range=[0, 1],
        height=320,
        margin=dict(l=50, r=20, t=50, b=40),
    )
    mo.vstack(
        [
            token_figure,
            mo.md("**Ten sampled tokens:** " + ", ".join(sampled)),
            mo.md(
                "*Illustrative only: the scores are made up, and a real model "
                "chooses among tens of thousands of tokens.*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def stage_controls(mo):
    stage_choice = mo.ui.radio(
        options=["After mid-training", "After SFT", "After RLHF"],
        value="After mid-training",
        label="Which stage has the model finished?",
        inline=True,
    )
    stage_choice
    return (stage_choice,)


@app.cell(hide_code=True)
def stage_response(mo, stage_choice):
    stage_prompt = "Summarise this assay protocol in three bullet points."
    stage_replies = {
        "After mid-training": (
            "Summarise this assay protocol in three bullet points.\n"
            "Summarise the results in a table.\n"
            "List the reagents that you would need to repeat the assay.\n"
            "Describe the controls that the authors used..."
        ),
        "After SFT": (
            "- Cells are plated and treated with the compound for 24 hours.\n"
            "- Viability is read out with a luminescence assay.\n"
            "- Each condition is run in triplicate with a vehicle control."
        ),
        "After RLHF": (
            "Great question! Here's a concise summary of the protocol:\n\n"
            "- Cells are plated and treated with the compound for 24 hours.\n"
            "- Viability is read out with a luminescence assay.\n"
            "- Each condition is run in triplicate with a vehicle control.\n\n"
            "Let me know if you'd like me to expand on any of these steps!"
        ),
    }
    mo.vstack(
        [
            mo.md(f"**Prompt:** {stage_prompt}"),
            mo.md("**Response:**"),
            mo.plain_text(stage_replies[stage_choice.value]),
            mo.md(
                "*Illustrative only: I made up these responses to show the kind "
                "of change that each stage makes. They aren't real model outputs.*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def rlvr_controls(mo):
    start_rate = mo.ui.slider(
        start=0.0,
        stop=20.0,
        step=0.5,
        value=5.0,
        label="Starting success rate (%)",
        show_value=True,
    )
    rollouts = mo.ui.slider(
        start=10,
        stop=200,
        step=10,
        value=100,
        label="Attempts per problem",
        show_value=True,
    )
    mo.vstack([start_rate, rollouts])
    return rollouts, start_rate


@app.cell(hide_code=True)
def rlvr_chart(go, mo, np, rollouts, start_rate):
    def simulate_rlvr(rate, attempts, rounds, seed):
        """Toy RLVR loop: the success rate only moves when some attempts succeed."""
        generator = np.random.default_rng(seed)
        history = [rate]
        current = rate
        for round_number in range(rounds):
            successes = generator.binomial(attempts, current)
            observed = successes / attempts
            current = min(1.0, current + 2.0 * observed * (1.0 - current))
            history.append(current)
        return history

    success_history = simulate_rlvr(start_rate.value / 100, rollouts.value, 20, 7)
    no_signal_chance = (1 - start_rate.value / 100) ** rollouts.value

    rlvr_figure = go.Figure(
        go.Scatter(
            x=list(range(len(success_history))),
            y=success_history,
            mode="lines+markers",
            line_color="#e45756",
            hovertemplate="Round %{x}: %{y:.0%}<extra></extra>",
        )
    )
    rlvr_figure.update_layout(
        title="Toy training run",
        xaxis_title="Round of training",
        yaxis_title="Success rate",
        yaxis_tickformat=".0%",
        yaxis_range=[-0.02, 1.02],
        height=320,
        margin=dict(l=50, r=20, t=50, b=40),
    )
    mo.vstack(
        [
            rlvr_figure,
            mo.md(
                f"At the starting success rate, the chance that a round of "
                f"{rollouts.value} attempts has no successes at all, "
                f"and so nothing to reward, is **{no_signal_chance:.0%}**."
            ),
            mo.md(
                "*Illustrative only: a cartoon of the idea, where each round "
                "nudges the success rate up in proportion to how often the "
                "model succeeded. Real training is far more involved.*"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def frontier_controls(mo):
    rl_effort = mo.ui.slider(
        start=0.0,
        stop=1.0,
        step=0.1,
        value=0.6,
        label="Training effort on checkable tasks",
        show_value=True,
    )
    rl_effort
    return (rl_effort,)


@app.cell(hide_code=True)
def frontier_chart(go, mo, np, rl_effort):
    def make_toy_tasks(count, seed):
        """Make up tasks with a difficulty and a flag for whether a grader exists."""
        generator = np.random.default_rng(seed)
        difficulty = generator.uniform(0, 1, count)
        checkable = generator.uniform(0, 1, count) < 0.5
        noise = generator.normal(0, 0.06, count)
        return difficulty, checkable, noise

    def toy_success(difficulty, checkable, noise, effort):
        """Success falls with difficulty; checkable tasks get a boost from training effort."""
        base = 0.85 - 0.7 * difficulty
        boost = effort * 0.45 * checkable * (base > 0.2)
        return np.clip(base + boost + noise, 0, 1)

    task_difficulty, task_checkable, task_noise = make_toy_tasks(60, 11)
    task_success = toy_success(task_difficulty, task_checkable, task_noise, rl_effort.value)

    frontier_figure = go.Figure()
    for flag, name, colour in [(True, "A grader exists", "#54a24b"), (False, "Hard to grade", "#b279a2")]:
        mask = task_checkable == flag
        frontier_figure.add_trace(
            go.Scatter(
                x=task_difficulty[mask],
                y=task_success[mask],
                mode="markers",
                name=name,
                marker=dict(size=9, color=colour),
                hovertemplate="Difficulty %{x:.2f}, success %{y:.0%}<extra></extra>",
            )
        )
    frontier_figure.update_layout(
        title="Made-up tasks",
        xaxis_title="How hard the task feels to a person",
        yaxis_title="Model success",
        yaxis_tickformat=".0%",
        yaxis_range=[-0.02, 1.02],
        height=340,
        legend=dict(orientation="h", y=-0.25),
        margin=dict(l=50, r=20, t=50, b=40),
    )
    mo.vstack(
        [
            frontier_figure,
            mo.md(
                "*Illustrative only: these tasks are made up to sketch my hunch, "
                "not measured. At the same difficulty, tasks with a grader end up "
                "higher, which gives the edge its jagged shape.*"
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
