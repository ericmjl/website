# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "plotly",
# ]
# ///
"""Interactive charts for the post "2026 in numbers".

Every figure here comes from the verified counts in the post: blog posts and
public GitHub contributions by month, Orangetheory classes booked by month,
audiobooks bought on Libro.fm, tokens used by provider,
and the dated trips, teaching sessions, talks,
and panel across the year. Counts run from January 1 to December 17, 2026,
except gym bookings, which run through December 16. The ski trip on
December 23 to 26 is still ahead.
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def imports():
    import marimo as mo
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    return go, make_subplots, mo


@app.cell(hide_code=True)
def year_data():
    months = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]
    posts_by_month = [5, 2, 6, 2, 4, 7, 7, 2, 5, 5, 2, 2]
    github_by_month = [831, 285, 338, 132, 605, 465, 484, 464, 976, 1042, 1699, 611]
    gym_months = ["Aug", "Sep", "Oct", "Nov", "Dec"]
    gym_booked_by_month = [6, 12, 13, 9, 7]
    audiobooks = [
        ("2026-01-08", "Make It Stick"),
        ("2026-01-08", "Grit"),
        ("2026-03-02", "Strong Ground"),
        ("2026-03-09", "Where Good Ideas Come From"),
        ("2026-03-13", "Mastery"),
        ("2026-03-13", "Essentialism"),
        ("2026-05-10", "Effortless"),
        ("2026-05-19", "Designing Your Life"),
        ("2026-07-07", "The Code Breaker"),
        ("2026-07-26", "Auctions"),
        ("2026-08-12", "Who Not How"),
        ("2026-08-29", "Co-Existence"),
        ("2026-11-24", "AI Native"),
    ]
    # (start, end, label, category). Trips end on their last day.
    year_events = [
        ("2026-02-03", "2026-02-03", "KASBP Boston talk", "Talk or panel"),
        (
            "2026-04-03",
            "2026-04-03",
            "Agent-Assisted Data Science workshop (SciPy fundraiser)",
            "Teaching",
        ),
        ("2026-04-16", "2026-04-24", "London, family vacation", "Family trip"),
        ("2026-04-28", "2026-04-28", "ODSC East workshop", "Teaching"),
        ("2026-05-19", "2026-05-19", "Bio-IT World workshop W2", "Teaching"),
        ("2026-06-03", "2026-06-03", "Festival of Genomics workshop", "Teaching"),
        ("2026-06-10", "2026-06-10", "Data-Driven Pharma East talk", "Talk or panel"),
        ("2026-06-17", "2026-06-19", "Camping in Epsom, NH", "Family trip"),
        ("2026-07-12", "2026-07-19", "SciPy 2026, Minneapolis", "Work trip"),
        (
            "2026-07-13",
            "2026-07-13",
            "SciPy tutorial: Building a Deep Research Agent",
            "Teaching",
        ),
        (
            "2026-07-14",
            "2026-07-14",
            "SciPy tutorial: Network Analysis Made Simple",
            "Teaching",
        ),
        ("2026-07-17", "2026-07-17", "SciPy talk: canvas-chat", "Talk or panel"),
        ("2026-08-24", "2026-08-27", "White Mountains vacation", "Family trip"),
        ("2026-09-14", "2026-09-17", "KENX AI in GxP, Raleigh", "Work trip"),
        (
            "2026-09-18",
            "2026-09-18",
            "UMass Chan bootcamp: How AI actually works",
            "Teaching",
        ),
        (
            "2026-10-02",
            "2026-10-02",
            "UMass Chan bootcamp: research copilot demo",
            "Teaching",
        ),
        ("2026-10-24", "2026-10-25", "Church fall camp, Plainfield, NH", "Family trip"),
        (
            "2026-10-28",
            "2026-10-28",
            "AI Drug Discovery & Development Summit talk",
            "Talk or panel",
        ),
        (
            "2026-11-05",
            "2026-11-05",
            "NAAAP Boston Leadership Summit panel",
            "Talk or panel",
        ),
        (
            "2026-11-17",
            "2026-11-21",
            "San Francisco collaboration, then snake_case in Austin",
            "Work trip",
        ),
        ("2026-11-26", "2026-12-01", "Thanksgiving in San Diego", "Family trip"),
        (
            "2026-12-23",
            "2026-12-26",
            "Ski trip with Luke's family (upcoming)",
            "Family trip",
        ),
    ]
    colours = {
        "posts": "#4C78A8",
        "github": "#F58518",
        "gym": "#E45756",
        "audiobooks": "#72B7B2",
        "Family trip": "#54A24B",
        "Work trip": "#4C78A8",
        "Teaching": "#B279A2",
        "Talk or panel": "#EECA3B",
    }
    return (
        audiobooks,
        colours,
        github_by_month,
        gym_booked_by_month,
        gym_months,
        months,
        posts_by_month,
        year_events,
    )


@app.cell(hide_code=True)
def chart_helpers(go):
    def style_figure(fig, title, height=420, top_margin=92):
        # The title is an annotation in the top margin, on its own line under
        # the modebar, so it never runs into the modebar on narrow screens.
        fig.update_layout(
            template="plotly_white",
            height=height,
            margin=dict(l=50, r=16, t=top_margin, b=40),
            showlegend=False,
            hovermode="x unified",
            autosize=True,
        )
        fig.add_annotation(
            x=0.0,
            y=1.0,
            xref="paper",
            yref="paper",
            text="<b>"
            + ("<br>".join(title) if isinstance(title, tuple) else title)
            + "</b>",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            yshift=34,
            font=dict(size=15),
        )
        return fig

    def april_marker(fig, label):
        # Shade April and label the band inside the plotting area, in the
        # headroom above the tallest bar, so the label touches nothing else.
        fig.add_vrect(
            x0=-0.5 + 3,
            x1=0.5 + 3,
            fillcolor="#E45756",
            opacity=0.08,
            line_width=0,
        )
        rows = [1, 2] if len(fig.data) == 2 and fig.data[1].yaxis == "y2" else [1]
        for row in rows:
            axis_suffix = "" if row == 1 else str(row)
            fig.add_annotation(
                x="Apr",
                y=0.97,
                xref=f"x{axis_suffix}",
                yref=f"y{axis_suffix} domain",
                text=label,
                showarrow=False,
                yanchor="top",
                font=dict(size=11, color="#B23A48"),
            )
        return fig

    return april_marker, style_figure


@app.cell(hide_code=True)
def headline_cards(mo):
    def headline_card(value, label, note):
        note_html = (
            f'<div style="font-size:0.8rem;color:#6b7280;margin-top:2px;">{note}</div>'
            if note
            else ""
        )
        return (
            '<div style="border:1px solid #e5e7eb;border-radius:10px;padding:12px 14px;'
            'background:#fafafa;min-width:0;">'
            '<div style="font-size:1.9rem;font-weight:700;line-height:1.1;'
            f'color:#1f2937;">{value}</div>'
            f'<div style="font-size:0.9rem;color:#374151;margin-top:4px;">{label}</div>'
            f"{note_html}"
            "</div>"
        )

    cards = [
        headline_card("49", "Blog posts", ""),
        headline_card("7,932", "Public GitHub contributions", ""),
        headline_card("6", "Family trips", "Including the ski trip on Dec 23"),
        headline_card("9", "Conferences", "8 teaching sessions, 4 talks"),
        headline_card("13", "Audiobooks bought", "On Libro.fm"),
        headline_card("47", "Gym classes booked", "About 43 to 45 attended"),
        headline_card("57.7B+", "Tokens", "A lower bound"),
    ]
    mo.Html(
        "<style>"
        ".yin-cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));"
        "gap:12px;margin:8px 0;}"
        "@media (min-width:640px){.yin-cards{"
        "grid-template-columns:repeat(3,minmax(0,1fr));}}"
        ".yin-cards>div:last-child{grid-column:1/-1;}"
        "</style>"
        '<div class="yin-cards">' + "".join(cards) + "</div>"
    )
    return


@app.cell(hide_code=True)
def rhythm_controls(mo):
    rhythm_view = mo.ui.radio(
        options=["Side by side", "Blog posts", "GitHub contributions"],
        value="Side by side",
        label="Show:",
        inline=True,
    )
    return (rhythm_view,)


@app.cell(hide_code=True)
def rhythm_chart(
    april_marker,
    colours,
    github_by_month,
    go,
    make_subplots,
    months,
    posts_by_month,
    rhythm_view,
    style_figure,
):
    def build_rhythm(view):
        posts_trace = go.Bar(
            x=months,
            y=posts_by_month,
            name="Blog posts",
            marker_color=colours["posts"],
            hovertemplate="%{x}: %{y} posts<extra></extra>",
        )
        github_trace = go.Bar(
            x=months,
            y=github_by_month,
            name="Public GitHub contributions",
            marker_color=colours["github"],
            hovertemplate="%{x}: %{y} contributions<extra></extra>",
        )
        if view == "Blog posts":
            fig = go.Figure(posts_trace)
            fig.update_yaxes(title_text="Posts published", range=[0, 8.5])
            styled = style_figure(fig, ("Blog posts", "published each month"))
            return april_marker(styled, "April burnout")
        if view == "GitHub contributions":
            fig = go.Figure(github_trace)
            fig.update_yaxes(title_text="Public contributions", range=[0, 2050])
            styled = style_figure(fig, ("GitHub contributions", "by month"))
            return april_marker(styled, "April burnout")
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.16,
            subplot_titles=("Blog posts published", "Public GitHub contributions"),
        )
        fig.add_trace(posts_trace, row=1, col=1)
        fig.add_trace(github_trace, row=2, col=1)
        fig.update_yaxes(range=[0, 8.5], row=1, col=1)
        fig.update_yaxes(range=[0, 2050], row=2, col=1)
        fig.update_xaxes(categoryorder="array", categoryarray=months)
        styled = style_figure(fig, ("Writing and code", "across 2026"), height=600)
        return april_marker(styled, "April burnout")

    rhythm_fig = build_rhythm(rhythm_view.value)
    return (rhythm_fig,)


@app.cell(hide_code=True)
def rhythm_widget(mo, rhythm_fig, rhythm_view):
    mo.vstack([rhythm_view, rhythm_fig])
    return


@app.cell(hide_code=True)
def timeline_chart(colours, go, make_subplots, style_figure, year_events):
    def build_calendar():
        import datetime

        day = datetime.timedelta(days=1)
        year_start = datetime.date(2026, 1, 1)
        year_end = datetime.date(2026, 12, 31)
        # Weeks run Sunday to Saturday, like GitHub's contribution graph.
        grid_start = year_start - datetime.timedelta(
            days=(year_start.weekday() + 1) % 7
        )
        categories = ["Family trip", "Work trip", "Teaching", "Talk or panel"]
        priority = ["Family trip", "Work trip", "Talk or panel", "Teaching"]
        quiet_colour = "#ebedf0"

        events_by_day = {}
        for start, end, label, category in year_events:
            current = datetime.date.fromisoformat(start)
            last = datetime.date.fromisoformat(end)
            while current <= last:
                events_by_day.setdefault(current, []).append((label, category))
                current += day

        weeks = (year_end - grid_start).days // 7 + 1
        codes = {name: index + 1 for index, name in enumerate(categories)}
        z_rows = [[] for row in range(7)]
        text_rows = [[] for row in range(7)]
        for week in range(weeks):
            for row in range(7):
                date = grid_start + datetime.timedelta(days=week * 7 + row)
                if date < year_start or date > year_end:
                    z_rows[row].append(None)
                    text_rows[row].append("")
                    continue
                events = events_by_day.get(date, [])
                if events:
                    top = max(
                        (category for label, category in events), key=priority.index
                    )
                    z_rows[row].append(codes[top])
                    details = "<br>".join(
                        label + " (" + category.lower() + ")"
                        for label, category in events
                    )
                else:
                    z_rows[row].append(0)
                    details = "No trip, teaching, or talk"
                text_rows[row].append(
                    date.strftime("%A, %B ") + str(date.day) + "<br>" + details
                )

        steps = len(categories) + 1
        palette = [quiet_colour] + [colours[name] for name in categories]
        colorscale = []
        for index, colour in enumerate(palette):
            colorscale.append([index / steps, colour])
            colorscale.append([(index + 1) / steps, colour])

        # Two rows of about half a year each, so the tiles stay large on phones.
        # The second row starts with the week that holds July 1.
        split_week = (datetime.date(2026, 7, 1) - grid_start).days // 7
        columns = max(split_week, weeks - split_week)
        halves = [(0, split_week), (split_week, weeks)]

        fig = make_subplots(rows=2, cols=1, vertical_spacing=0.2)
        for part, (lo, hi) in enumerate(halves):
            pad = columns - (hi - lo)
            fig.add_trace(
                go.Heatmap(
                    z=[list(r[lo:hi]) + [None] * pad for r in z_rows],
                    x=list(range(columns)),
                    y=list(range(7)),
                    customdata=[list(r[lo:hi]) + [""] * pad for r in text_rows],
                    hovertemplate="%{customdata}<extra></extra>",
                    colorscale=colorscale,
                    zmin=-0.5,
                    zmax=steps - 0.5,
                    xgap=2,
                    ygap=2,
                    showscale=False,
                    hoverongaps=False,
                ),
                row=part + 1,
                col=1,
            )
            ticks = []
            labels = []
            for month in range(1, 13):
                first = datetime.date(2026, month, 1)
                week = (first - grid_start).days // 7
                if lo <= week < hi:
                    ticks.append(week - lo)
                    labels.append(first.strftime("%b"))
            fig.update_xaxes(
                tickvals=ticks,
                ticktext=labels,
                tickangle=0,
                showgrid=False,
                zeroline=False,
                side="top",
                fixedrange=True,
                range=[-0.5, columns - 0.5],
                row=part + 1,
                col=1,
            )
            fig.update_yaxes(
                tickvals=[1, 3, 5],
                ticktext=["Mon", "Wed", "Fri"],
                autorange="reversed",
                showgrid=False,
                zeroline=False,
                fixedrange=True,
                row=part + 1,
                col=1,
            )

        for name in categories:
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    marker=dict(size=12, color=colours[name], symbol="square"),
                    name=name,
                    hoverinfo="skip",
                    showlegend=True,
                ),
                row=2,
                col=1,
            )

        styled = style_figure(
            fig, "Trips, teaching, and talks in 2026", height=400, top_margin=84
        )
        styled.update_layout(
            hovermode="closest",
            showlegend=True,
            autosize=True,
            width=None,
            legend=dict(
                orientation="h",
                x=0.5,
                xanchor="center",
                y=-0.03,
                yanchor="top",
                font=dict(size=11),
                itemsizing="constant",
            ),
            margin=dict(l=40, r=10, t=84, b=64),
            plot_bgcolor="white",
        )
        # 13 px keeps the one-line title inside the card on a 375 px phone.
        styled.update_annotations(font=dict(size=13))
        return styled

    calendar_fig = build_calendar()
    calendar_fig
    return


@app.cell(hide_code=True)
def audiobooks_chart(audiobooks, colours, go, months, style_figure):
    def audiobook_counts():
        counts = {month: 0 for month in months}
        names = {month: [] for month in months}
        lookup = dict(
            zip(
                [
                    "01",
                    "02",
                    "03",
                    "04",
                    "05",
                    "06",
                    "07",
                    "08",
                    "09",
                    "10",
                    "11",
                    "12",
                ],
                months,
            )
        )
        for date, title in audiobooks:
            month = lookup[date[5:7]]
            counts[month] += 1
            names[month].append(title)
        return [counts[month] for month in months], [
            "<br>".join(names[month]) or "None" for month in months
        ]

    def build_audiobooks():
        book_counts, book_names = audiobook_counts()
        fig = go.Figure(
            go.Bar(
                x=months,
                y=book_counts,
                marker_color=colours["audiobooks"],
                customdata=book_names,
                hovertemplate="%{x}: %{y}<br>%{customdata}<extra></extra>",
                name="Audiobooks",
            )
        )
        fig.update_xaxes(categoryorder="array", categoryarray=months)
        fig.update_yaxes(title_text="Audiobooks bought", dtick=1)
        fig.update_layout(showlegend=False)
        return style_figure(fig, ("Audiobooks bought", "by month"))

    build_audiobooks()
    return


@app.cell(hide_code=True)
def gym_chart(colours, go, gym_booked_by_month, months, style_figure):
    def build_gym():
        booked = dict(zip(["Aug", "Sep", "Oct", "Nov", "Dec"], gym_booked_by_month))
        fig = go.Figure(
            go.Bar(
                x=months,
                y=[booked.get(month, 0) for month in months],
                marker_color=colours["gym"],
                hovertemplate="%{x}: %{y} classes booked<extra></extra>",
                name="Gym classes booked",
            )
        )
        fig.update_xaxes(categoryorder="array", categoryarray=months)
        fig.update_yaxes(title_text="Classes booked", range=[0, 17])
        fig.add_vline(
            x=6.5,
            line_dash="dot",
            line_color=colours["gym"],
            annotation_text="First class,<br>Aug 17",
            annotation_position="top left",
        )
        fig.update_layout(showlegend=False)
        return style_figure(fig, ("Orangetheory classes", "by month"))

    build_gym()
    return


@app.cell(hide_code=True)
def tokens_chart(colours, go, style_figure):
    # (provider, billions of tokens, hover detail)
    tokens_by_provider = [
        (
            "Z.ai (Jun-Dec billing)",
            29.10,
            "Z.ai billing exports, June 1 to December 21",
        ),
        (
            "Cursor",
            11.36,
            "Cursor usage exports, January 1 to December 23",
        ),
        (
            "Grok Bot",
            9.12,
            "Grok Bot usage exports, September to December 23",
        ),
        ("Ollama (mostly GB10)", 2.89, "Local logs"),
        ("Anthropic / Claude", 2.00, "Claude Code and OpenCode logs"),
        ("inkling (GB10 local)", 1.44, "OpenCode logs on the GB10"),
        ("Copilot & OpenCode free", 1.11, "GitHub Copilot and OpenCode free models"),
        ("OpenAI / Codex", 0.50, "Codex and OpenCode logs"),
        ("OpenRouter", 0.14, "OpenRouter 2026 activity dashboard"),
        ("Google & other", 0.05, "OpenCode Google models and others"),
    ]

    def build_tokens():
        rows = list(reversed(tokens_by_provider))
        fig = go.Figure(
            go.Bar(
                x=[value for name, value, detail in rows],
                y=[name for name, value, detail in rows],
                orientation="h",
                marker_color=colours["posts"],
                text=[f"{value:.2f}B" for name, value, detail in rows],
                textposition="outside",
                cliponaxis=False,
                customdata=[detail for name, value, detail in rows],
                hovertemplate=(
                    "%{y}: %{x:.2f} billion tokens<br>%{customdata}<extra></extra>"
                ),
                name="Tokens",
            )
        )
        fig.update_xaxes(
            title_text="Billion tokens", range=[0, 36], showgrid=True, fixedrange=True
        )
        fig.update_yaxes(automargin=True, tickfont=dict(size=12), fixedrange=True)
        styled = style_figure(fig, "2026 tokens by provider", height=420, top_margin=80)
        styled.update_layout(
            hovermode="closest",
            margin=dict(l=8, r=52, t=80, b=44),
        )
        # 13 px keeps the one-line title inside the card on a 375 px phone.
        styled.update_annotations(font=dict(size=13))
        return styled

    build_tokens()
    return


if __name__ == "__main__":
    app.run()
