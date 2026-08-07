import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

CSV_PATH = "build/simulation.csv"
TAIL_LENGTH = 150
FRAME_STRIDE = 1
FPS = 60
SAVE_MP4 = False
OUTPUT_FILE = "orbit.mp4"

AU = 1.495978707e11

df = pd.read_csv(CSV_PATH)
df = df.sort_values(["step", "id"]).reset_index(drop=True)

df["x_au"] = df["x"] / AU
df["y_au"] = df["y"] / AU

steps = np.sort(df["step"].unique())
body_ids = np.sort(df["id"].unique())

bodies = {}

for body_id in body_ids:
    body_df = df[df["id"] == body_id].sort_values("step")

    bodies[body_id] = {
        "x": body_df["x_au"].to_numpy(),
        "y": body_df["y_au"].to_numpy(),
    }

all_x = df["x_au"].to_numpy()
all_y = df["y_au"].to_numpy()

xmin, xmax = all_x.min(), all_x.max()
ymin, ymax = all_y.min(), all_y.max()

xpad = (xmax - xmin) * 0.15 + 0.2
ypad = (ymax - ymin) * 0.15 + 0.2

xmin -= xpad
xmax += xpad
ymin -= ypad
ymax += ypad

fig, ax = plt.subplots(figsize=(8, 8), dpi=120)

fig.patch.set_facecolor("black")
ax.set_facecolor("black")

ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
ax.set_aspect("equal")

ax.set_title(
    "N-Body Simulation",
    color="white",
    fontsize=16,
    pad=12
)

ax.set_xlabel("x (AU)", color="white")
ax.set_ylabel("y (AU)", color="white")

ax.tick_params(colors="white")

for spine in ax.spines.values():
    spine.set_color("white")

body_styles = {
    0: {
        "color": "#FFD34D",
        "glow_color": "#FFAA00",
        "size": 130,
        "trail_alpha": 0.55,
        "label": "Sun"
    },

    1: {
        "color": "#5DA9FF",
        "glow_color": "#1E90FF",
        "size": 55,
        "trail_alpha": 0.75,
        "label": "Earth"
    }
}

default_palette = [
    "#FF6B6B",
    "#6BCB77",
    "#4D96FF",
    "#FFD93D",
    "#B983FF",
    "#FF9F1C",
    "#2EC4B6",
    "#E71D36"
]

trails = {}
glows_outer = {}
glows_mid = {}
points = {}
labels = {}

for idx, body_id in enumerate(body_ids):
    style = body_styles.get(
        body_id,
        {
            "color": default_palette[idx % len(default_palette)],
            "glow_color": default_palette[idx % len(default_palette)],
            "size": 35,
            "trail_alpha": 0.65,
            "label": f"Body {body_id}"
        }
    )

    trail, = ax.plot(
        [],
        [],
        lw=1.5,
        color=style["color"],
        alpha=style["trail_alpha"]
    )

    trails[body_id] = trail

    glows_outer[body_id] = ax.scatter(
        [],
        [],
        s=style["size"] * 8,
        c=style["glow_color"],
        alpha=0.08,
        linewidths=0
    )

    glows_mid[body_id] = ax.scatter(
        [],
        [],
        s=style["size"] * 3.2,
        c=style["glow_color"],
        alpha=0.18,
        linewidths=0
    )

    points[body_id] = ax.scatter(
        [],
        [],
        s=style["size"],
        c=style["color"],
        alpha=1.0,
        edgecolors="none"
    )

    labels[body_id] = ax.text(
        0,
        0,
        style["label"],
        color="white",
        fontsize=9,
        ha="left",
        va="bottom"
    )

time_text = ax.text(
    0.02,
    0.96,
    "",
    transform=ax.transAxes,
    color="white",
    fontsize=11,
    ha="left",
    va="top"
)

def set_scatter_position(scatter, x, y):
    scatter.set_offsets(np.array([[x, y]]))

def init():
    artists = []

    for body_id in body_ids:
        trails[body_id].set_data([], [])

        set_scatter_position(
            glows_outer[body_id],
            np.nan,
            np.nan
        )

        set_scatter_position(
            glows_mid[body_id],
            np.nan,
            np.nan
        )

        set_scatter_position(
            points[body_id],
            np.nan,
            np.nan
        )

        labels[body_id].set_position(
            (np.nan, np.nan)
        )

        artists.extend([
            trails[body_id],
            glows_outer[body_id],
            glows_mid[body_id],
            points[body_id],
            labels[body_id]
        ])

    time_text.set_text("")
    artists.append(time_text)

    return artists

def update(frame_idx):
    step_idx = frame_idx * FRAME_STRIDE

    if step_idx >= len(steps):
        step_idx = len(steps) - 1

    current_step = steps[step_idx]

    current_rows = df[
        df["step"] == current_step
    ]

    current_time = current_rows["time"].iloc[0]

    artists = []

    for body_id in body_ids:
        x = bodies[body_id]["x"]
        y = bodies[body_id]["y"]

        if step_idx >= len(x):
            continue

        px = x[step_idx]
        py = y[step_idx]

        start = max(
            0,
            step_idx - TAIL_LENGTH
        )

        trails[body_id].set_data(
            x[start:step_idx + 1],
            y[start:step_idx + 1]
        )

        set_scatter_position(
            glows_outer[body_id],
            px,
            py
        )

        set_scatter_position(
            glows_mid[body_id],
            px,
            py
        )

        set_scatter_position(
            points[body_id],
            px,
            py
        )

        labels[body_id].set_position(
            (px + 0.03, py + 0.03)
        )

        artists.extend([
            trails[body_id],
            glows_outer[body_id],
            glows_mid[body_id],
            points[body_id],
            labels[body_id]
        ])

    days = current_time / 86400.0

    time_text.set_text(
        f"Day: {days:.1f}"
    )

    artists.append(time_text)

    return artists

num_frames = max(
    1,
    len(steps) // FRAME_STRIDE
)

ani = FuncAnimation(
    fig,
    update,
    frames=num_frames,
    init_func=init,
    interval=1000 / FPS,
    blit=True
)

plt.tight_layout()

if SAVE_MP4:
    ani.save(
        OUTPUT_FILE,
        fps=FPS
    )

    print(
        f"Saved animation to {OUTPUT_FILE}"
    )

else:
    plt.show()