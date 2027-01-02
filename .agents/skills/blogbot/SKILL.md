---
name: blogbot
description: Generate social media posts and blog content from local blog posts, and schedule posts to Buffer via the buffer MCP server. Use when asked to create LinkedIn posts, BlueSky posts, Substack posts, summaries, tags, or banner images for blog posts, or to schedule/share a blog post to social media through Buffer. Also sync the Substack newsletter schedule with Buffer (every Buffer blog promo gets a same-instant scheduled Substack edition). The banner is automatically saved as logo.webp in the blog post directory. Works with blog post slugs from content/blog/. Triggers: "generate a linkedin post", "create a bluesky post", "substack post for", "summarize this blog", "get tags for blog", "create a banner for", "schedule a post", "share my blog post", "add to buffer", "sync substack with buffer", "sync my substack schedule".
---

# Blogbot

Generate social media posts and blog content from your local blog posts, and
schedule them to Buffer.

> **Worktree usage — always run via the RELATIVE path from inside the worktree.**
> Every script's `find_repo_root()` walks up from `Path(__file__).parent` to find
> `.git`. If you run a script via the MAIN REPO's **absolute** path
> (`uv run /Users/ericmjl/github/website/.agents/.../summary.py <slug>`) while
> editing a blog post that only exists in a git worktree (`website-quantum-ml`),
> `__file__` anchors in the main repo and `find_repo_root()` resolves to the main
> repo (on `main`) — which does not have the worktree's blog post, so you get a
> `FileNotFoundError`. Instead `cd` into the worktree and run the **relative**
> path shown in each example below (`uv run .agents/skills/blogbot/scripts/...`);
> `__file__` then resolves to the worktree's own copy and `find_repo_root()` finds
> the worktree's `.git` file correctly.

## Available Scripts

### Social Media Posts

**LinkedIn Post** - Generates a structured LinkedIn post with hook, authority elements, main content, CTA, and hashtags:
```bash
uv run .agents/skills/blogbot/scripts/linkedin_post.py <blog_slug>
```

**BlueSky Post** - Generates a concise BlueSky post (< 283 chars) optimized for engagement:
```bash
uv run .agents/skills/blogbot/scripts/bluesky_post.py <blog_slug>
```

**Substack Post** - Generates a Substack post (single title, no A/B variants):
```bash
uv run .agents/skills/blogbot/scripts/substack_post.py <blog_slug>
```

### Blog Content

**Summary** - Generates a 100-word summary in first person:
```bash
uv run .agents/skills/blogbot/scripts/summary.py <blog_slug>
```

> **Scrub the output before writing it into `contents.lr`.** `summary.py`'s
> prompt historically mandated a `[URL]` placeholder and a "read on"
> enticement (both now removed from the script). If you ever regenerate a
> summary and see either, strip them:
> - **No `[URL]` placeholder** — the `contents.lr` `summary:` field is the
>   post's own meta-description (shown on the blog index / for SEO), so it
>   is self-contained with no link to insert.
> - **No "Read on!" / "Read on to find out!" / "read more" tail** — the HTML
>   template (`templates/macros/blog.html`, lines ~238/244) already renders
>   a `Read on...` / `(read more)` link immediately after the summary. Any
>   such tail duplicates it. End the summary at the question instead.
>
> This mirrors the em-dash scrubbing rule (see AGENTS.md: no em dashes).

**Tags** - Generates 10 tags (max 2 words each, 7+ one-word tags):
```bash
uv run .agents/skills/blogbot/scripts/tags.py <blog_slug>
```

> **Verify tags for typos before writing them into `contents.lr`.** LLMs
> produce typos in short structured outputs like tags — duplicated letters
> (e.g. "aiaagents" instead of "ai agents"), missing spaces, or malformed
> compound words. Read every generated tag, confirm it is a real word or
> phrase, and fix or drop any typo before persisting. This is the tag-form
> sibling of the summary scrubbing rule above.

**Banner** - Writes an image prompt with Z.ai GLM-5.2 (via `_glm.py`), generates
the banner on the self-hosted stable-diffusion.cpp server on Eric's GB10, and saves
it as `logo.webp` in the blog post directory (RGB, WebP quality 95). No OpenAI
services are used:
```bash
uv run .agents/skills/blogbot/scripts/banner.py <blog_slug>
```

Image server configuration (all optional, read from `.env` or the environment;
`ZAI_API_KEY` is still required for the prompt-writing step):

- `BLOGBOT_IMAGE_BASE_URL`: image server base URL including `/v1`. Default is
  FLUX.2-klein-4B at `http://gb10.golden-crocodile.ts.net:8111/v1`. For
  Z-Image-Turbo use `http://gb10.golden-crocodile.ts.net:8110/v1`.
- `BLOGBOT_IMAGE_SIZE`: `WxH`, default `1536x1024`.
- `BLOGBOT_IMAGE_STEPS`: sampling steps. Unset uses the server default (4 for
  FLUX.2-klein, 8 for Z-Image-Turbo).
- `BLOGBOT_IMAGE_API_KEY`: bearer token, only if the server runs with `--api-key`.
- `BLOGBOT_IMAGE_TIMEOUT`: seconds, default 600.

The machine running the script must be on the tailnet (the GB10 is at
`gb10.golden-crocodile.ts.net`). Expect about 15 s per FLUX image and about 30 s per
Z-Image image, plus model load time on the first request after 5 idle minutes.
The server runs as the `sd-flux2-klein` (port 8111) and `sd-zimage` (port 8110)
Docker containers on the GB10, started with `~/sdcpp/run-sd.sh flux|zimage` on
the GB10. Each container allows requests addressed to
`gb10.golden-crocodile.ts.net:<port>` via `--cors-origins`; use that hostname (or the
tailscale IP) as the URL host, since the server rejects other Host headers.

Review every generated banner before using it. Image models sometimes paint
digits or glyphs on calendars, book pages, or app icons. The prompt
writer is told to avoid those objects, but look at the image anyway.

## Usage Examples

```bash
# Generate a LinkedIn post for a blog post
uv run .agents/skills/blogbot/scripts/linkedin_post.py a-practical-guide-to-securing-secrets-in-data-science-projects

# Get tags for a blog post
uv run .agents/skills/blogbot/scripts/tags.py a-practical-guide-to-securing-secrets-in-data-science-projects

# Create a banner image
uv run .agents/skills/blogbot/scripts/banner.py a-practical-guide-to-securing-secrets-in-data-science-projects
```

Run any script without arguments to see a list of available blog posts.

## Reviewing Blog Posts with Eric (options-first)

Use this workflow when drafting a blog post and when choosing its title,
summary, and banner. Let Eric compare options and choose before you finalize
each part.

### Drafting

- Before drafting, agree with Eric on the main points and a rough structure.
  Then build the draft up step by step from his feedback. Full-length drafts
  written before the points are agreed give him too much text to compare.
- Several models can write the draft, each in its own T3 Code thread on Eric's
  MacBook Pro. Have each model draft the post section by section, sticking to
  the agreed points, and show the results side by side for Eric to critique.
- Vary the length of each section according to how much Eric said about it.
  Stay close to his own wording so that the draft sounds like him.
- Each option must write every section independently. Do not copy passages
  from earlier drafts verbatim into the options.

### Review surface

- Serve an editable HTML contact sheet over Eric's tailnet from his MacBook
  Pro. Do not use Canvas or a local HTML file. An existing example is
  `~/rubiks-contact-sheet/` (port 8766).
- Run a server built with the Python standard library that saves edits,
  comments, and picks to a separate JSON file for each page route. Use
  localStorage as a fallback.
- Let Eric edit the text, leave comments on each option, and pick his
  favorites. Use a layout that spans his wide screen.
- Add a one-click **Copy feedback** button that exports his picks and comments,
  along with a diff of the original text against his edited text.

### Titles

- Offer several titles and slugs for Eric to choose from before the PR is
  final, because he has retitled posts after the first draft.
- For a reflective post, he has preferred "What X taught me about Y" to
  "How I...".

### Summaries

- Write 4 summary options, each from a different prompt or angle. They do not
  need to come from different models.
- Show them anonymized on the contact sheet, labeled A to D, and hide which
  prompt or model produced each one behind a reveal toggle.
- Eric may pick one or combine them, for example by taking the opening line
  from one option and the body from another.
- Every summary, including a combined one, must start with "In this post, …",
  use first person, be 100 words or fewer, end with a question, and contain
  no em dashes.

### Banners

- Generate 4 options with FLUX.2-klein, one image per distinct prompt or
  concept. Use the richer watercolor style from earlier in 2026 and match
  previous banners in that style; Eric says "Watercolor is my style".
- Check every image for visual errors before showing it to Eric, such as a
  puzzle cube with the wrong number of squares or faces that look like puzzle
  pieces. Regenerate any image that has such errors.
- Show the options on the contact sheet with each prompt directly under its
  image. Save the chosen image as `logo.webp`.

### Merging

- The site publishes a post as soon as its PR merges, even if its `pub_date`
  is in the future. Make sure Eric has finished reviewing the post, title,
  summary, and banner before merging, and merge only when he approves.

## Drafting Social Posts for Review (options-first)

When the user asks to DRAFT social posts for a blog post (as distinct from
running a script once and scheduling the output), the workflow is
OPTIONS-FIRST, and the posts must follow BOTH the tuned template structure
AND the marketing-copy lens. This is the iteration loop the user uses to
refine this skill itself.

Stated 2026-07-27: "options + samples for each please, and then we're going
to use the feedback to update the blogbot skill." Recurring theme (2026-06-16):
"I have tuned the post content and structure (especially on LinkedIn) to
follow a pattern that works" — respect the tuned structure, do not hand-write
freeform posts that bypass the template.

### 1. Follow the pydantic template structure verbatim

Whether the post comes from a script or is hand-drafted as a review variant,
it MUST conform to the schemas the scripts use:

- **LinkedIn** (`linkedin_post.py` → `LinkedInPost`): a 3-line `hook`
  (line1 context-lean setup <60 chars; line2 scroll-stop interjection;
  line3 curiosity gap), `authority_elements` (each: story_type + content +
  specific_example), `main_content` sections (content + section_type),
  `call_to_action`, `ending_question`, `hashtags` (max 5).
- **BlueSky** (`bluesky_post.py` → `BlueSkyPost`): `strong_hook`,
  `clear_stance`, `value_delivery`, optional `call_to_action` (no URL),
  `hashtags` (max 2), `url` (defaults to the post URL). Total body
  (without URL) must be 100-283 chars; the pydantic validator enforces this
  and will reject longer output.

Present multiple OPTIONS (typically 2-3) per platform, each filling these
fields, so the user can pick a direction before anything is scheduled.

### 2. Treat promotional social posts as MARKETING COPY

A social post that promotes a blog post exists to earn CLICKS, not to
showcase authorial voice-credentials. Apply the `marketing-copy` skill
lens (load it if available):

- Lead with the READER's self-interest / pain, not the author's origin
  story or the evidence's credentials.
- Problem-agitation BEFORE solution: name what the reader is doing wrong
  (using AI to "learn" but retaining nothing) before the fix.
- Sell BENEFITS, not features: "test the concepts in your browser so they
  stick", not "6 interactive widgets".
- End strong: punchy close, no hedging, no caveats that undermine the thesis.
- Plain language; plausible CTA; rhetorical questions so the reader self-inserts.

This is the social-post sibling of the self-interest framing rule (memory
#104 for landing/guide pages). Pair with the em-dash-scrubbing and
write-like-eric voice rules already in this skill — marketing STRUCTURE
governs persuasion; those govern voice and mechanics respectively.

### 3. Close the loop into the skill

After the user picks a direction and gives feedback, treat that feedback as
an input to UPDATE this skill (prompt tweaks, template field adjustments,
post-processing guards). The options-first loop is how this skill evolves.

## CRITICAL: Run Scripts Sequentially, Never in Parallel

All blogbot generation scripts (linkedin_post.py, bluesky_post.py,
substack_post.py, summary.py, tags.py) share a single llamabot sqlite
database that enforces UNIQUE constraints on `prompts.hash`. Running two
or more concurrently causes `sqlite3.IntegrityError` (UNIQUE constraint
failed: prompts.hash) because both processes try to insert the same
prompt at once.

This is an **exception to the general AGENTS.md rule to prefer parallel
subagents.** When generating posts for one or more blog posts, run each
script one after the other, not in a parallel batch. If one fails due to
a race, simply re-run it sequentially after the others complete (the
retry succeeds because there is no longer contention).

## Audit Before Queueing (decide what to schedule next)

TRIGGER (2026-09-24): this audit-and-fill runs AUTOMATICALLY right after
every blog post merge - do not wait to be asked. The full procedure lives in
the website-blog-publishing skill under "Post-merge socials bundle
(AUTO-TRIGGER)"; the Substack half is the section below.

Before generating or queueing NEW social posts, FIRST audit Buffer's current
state to ground the decision in what is already scheduled/sent. This is a
PRE-scheduling AUDIT and is distinct from the POST-scheduling VERIFICATION
below (which checks for collisions AFTER a batch is queued).

- Pre-audit answers: "What gaps exist? What should I queue next?"
- Post-verify answers: "Did I schedule correctly? Any same-day collisions?"

Workflow (observed 2026-07-19: "query buffer for what latest social media
posts we have made. I want to know what we need to queue up"):

1. `list_channels` for the organization to get channel IDs (LinkedIn,
   BlueSky, etc.).
2. `list_posts` on each channel with a date filter covering recent sent +
   upcoming scheduled posts (e.g. last 30 days through next 30 days).
3. Map the results to the blog cadence: which weeks already have a post,
   which are free, and which blog slugs have NO social promo yet.
4. PROPOSE what to queue next based on the gaps. Do not blindly generate
   posts for the most recent blog slug without confirming it is not already
   scheduled.

This is the data-driven entry point to the scheduling workflow. The
one-post-per-week cadence and cross-channel sync rules (below) then govern
HOW the proposed posts are dated, not WHETHER to propose them.

Connects to: pub_date is coupled to the post URL via Lektor slug_format,
and already-scheduled Buffer posts embed that URL, so the audit also
surfaces any post whose pub_date has since moved and whose Buffer links
would now be stale.

## Social Post Quality: Marketing-Copy Principles

The blogbot scripts (linkedin_post.py, bluesky_post.py) now embed marketing-copy
principles in their prompts. The generated posts should:

1. **Lead with the reader's pain** (problem-agitation), not the author's origin story or credentials. "You asked ChatGPT to explain something. Two days later you couldn't recall it." beats "I spent the summer reading research."
2. **Sell benefits, not features.** "You can practice this in your browser" beats "6 interactive widgets."
3. **Make the CTA plausible.** Name a specific action the reader can take today: "Try the prompt swap on one thing you're studying." beats "Read my post."
4. **End with a self-insertion question** that makes the reader feel the benefit: "Could you reproduce that explanation from memory right now?"
5. **No em dashes.** Scrub them from all generated social copy.

## Options-First Workflow (present before scheduling)

When generating social posts for a blog post, present 3 options per platform
(LinkedIn, BlueSky) in the chat BEFORE scheduling. Let the user pick which angle
works. This mirrors the write-like-eric paragraph-by-paragraph vibe loop:
voice and angle decisions are the user's to make, not the agent's.

Each option should take a **genuinely different angle**:
- Option A: Problem-agitation (reader's pain first)
- Option B: Self-interest (one-swap / one-benefit framing)
- Option C: Stakes / audience-specific (for educators, managers, etc.)

After the user picks, schedule via `addToQueue` to both channels. Do not
schedule before the user has chosen.

## One-Click Scheduling to Buffer

The **buffer** MCP server (configured in `opencode.json`) connects opencode to
your Buffer account. It exposes tools to list channels, create posts, and
schedule them. The `/schedule-post` command ties blogbot generation together
with Buffer scheduling in one shot.

**One-click button:**

```
/schedule-post <blog_slug>
```

This command:

1. Reads the blog post and builds its public URL
   (`https://ericmjl.github.io/blog/YYYY/M/d/slug/`, no leading zeros on
   month/day, derived from `pub_date`).
2. Asks which platform(s) to post to (LinkedIn, BlueSky).
3. Generates the post copy with the matching blogbot script and fills in the
   `[URL]` placeholder with the real URL.
4. Shows you the copy for approval.
5. Asks whether to queue, schedule at a specific time, or share now.
6. Pushes the post to Buffer through the buffer MCP server.

When scheduling manually (without the command), use the buffer MCP `create_post`
tool. It wraps Buffer's `createPost` GraphQL mutation, whose input takes `text`,
`channelId`, `schedulingType: automatic`, and a `mode` of `addToQueue`,
`customScheduled` (+ `dueAt` ISO timestamp), or `shareNow`. Handle both the
`PostActionSuccess` and `MutationError` response shapes.

## Cross-Channel Scheduling Sync (one post per week)

- Each BLOG POST shares ONE release date across ALL channels (LinkedIn, BlueSky, etc.). The same post goes out on the same day everywhere; never give a single post different days per channel.
- Stagger posts ONE PER WEEK. N posts span N consecutive weeks (e.g. 3 posts -> July 2, July 9, July 16). Two posts landing on the same calendar day is wrong even across different channels, because the blog cadence is weekly.
- BlueSky is the source of truth. When channel schedules disagree, reconcile every channel to the BlueSky per-post dates. (Observed 2026-06-17: LinkedIn had two posts batched on July 2 while BlueSky staggered them; the fix was to realign LinkedIn's dates to BlueSky's.)
- VERIFY before finishing a scheduling job: call list_posts on each channel, extract dueAt per blog slug, and confirm (a) every slug has the SAME date on every channel, and (b) no two distinct slugs share a date. Treat this post-schedule sync check as mandatory, just like the URL-verification pre-check. This is exactly the kind of cross-channel drift that is invisible until the user reads the Buffer calendar.
- YouTube videos (uploaded DIRECTLY to YouTube, not via Buffer's Shorts-only integration) MUST be released on the same date the corresponding blog post is scheduled on Buffer. Buffer is the canonical publication date for the whole content bundle. If a video is set to go live earlier or later than the Buffer post, reschedule the VIDEO to match Buffer, never the other way around. Before uploading/scheduling a YouTube video for a blog post, call list_posts on Buffer, read the post's dueAt, and align the video's publish time to it. (Observed 2026-06-25: user stated "my youtube videos need to be released in sync with the buffer posts" after a video was set to publish ahead of its Buffer-scheduled blog post.)

## YouTube via Buffer (Shorts-only, portrait required)

Buffer's YouTube channel integration only accepts vertical (portrait) videos
and treats every upload as a YouTube Short. There is no `type` field in the
`metadata.youtube` schema of the buffer `create_post` tool to override this:
Buffer infers Short-vs-regular from dimensions and rejects anything that is
not 9:16.

Constraint:
- Submitting a landscape video (e.g. 1920x1080) fails with: "Video must be
  vertical (portrait orientation) for YouTube Shorts."
- Required aspect ratio: 9:16 portrait (e.g. 1080x1920).

Workflow when scheduling a Remotion-rendered video to YouTube via Buffer:
1. Confirm the composition is portrait (1080x1920). If only a landscape
   composition exists, register a portrait variant in `Root.tsx` and render it
   before scheduling.
2. Use a direct-download URL for the video asset (e.g. tmpfiles.org
   `https://tmpfiles.org/dl/<id>/<filename>`, not the `/w-` preview page).
   Buffer fetches and re-hosts the video at post-creation time, so a
   short-lived URL is acceptable as long as it is reachable when `create_post`
   runs.
3. Always pass `metadata.youtube.title` and `metadata.youtube.categoryId`
   (both required by the schema).

Reference: the `blog-video` skill already targets 9:16 vertical; this note
explains WHY portrait is mandatory for Buffer distribution.

## Rescheduling Existing Buffer Posts

- When asked to move an already-scheduled post to a new date (e.g. two posts landed on the same day and need spreading out), use buffer edit_post — NOT create_post/delete+recreate. Critical: edit_post RE-VALIDATES THE WHOLE POST and does NOT merge with stored data, so you must carry every field forward from get_post and change only what the user asked to change.

Workflow:
1. list_posts (or get_post) to read the current post: text, assets, metadata, schedulingType, shareMode.
2. Carry ALL of those forward unchanged. Map stored assets to edit_post shape (use source->url, thumbnail->thumbnailUrl).
3. Change ONLY: mode='customScheduled' + dueAt=<new ISO 8601 datetime with tz offset>. Keep schedulingType from get_post.
4. If get_post returns schedulingType: null (common), pass schedulingType='automatic' — it matches auto-publish channels and edit_post requires the field.
5. Pass text and metadata verbatim. Dropping a required metadata field (e.g. instagram.type) will reject the edit.

Gotcha: do NOT trust a reference schedule blindly. If the user says 'follow the Bluesky schedule', verify that schedule does not ALSO have same-day collisions before mirroring it. Compute the ideal cadence independently.

## Scheduling Cadence

- Default cadence: ONE post per week per channel, spread evenly across the publishing window. When scheduling a batch of blog posts to LinkedIn/Bluesky, do NOT stack two posts on the same date even if the queue allows it. Stagger them weekly (e.g. week 1, week 2, week 3...). Before finishing a scheduling batch, verify each channel has no same-day duplicates. Keep LinkedIn and Bluesky in sync (same post on the same week) unless told otherwise.

- **Use `addToQueue`, NOT `customScheduled`, for blog post scheduling.** The channel's queue already has the correct time slots configured (e.g. 7 AM). `addToQueue` places the post in the next available weekly slot automatically. Do NOT hardcode a `dueAt` time. Do NOT use `customScheduled` unless the user EXPLICITLY asks for a specific time ("post at 3 PM", "schedule for Tuesday morning"). Observed 2026-07-19: the agent hardcoded `dueAt: 11:00 AM EDT` via `customScheduled` instead of using `addToQueue`, which placed posts at 11 AM instead of the queue's 7 AM slot. The user had to manually fix the times. The root cause: the agent saw inconsistent times in the existing schedule (one `addToQueue` post at 7 AM, one `customScheduled` post at 11 AM) and "picked a consistent time" instead of trusting the queue. Trust the queue. Pass `mode: "addToQueue"` + `schedulingType: "automatic"` with no `dueAt`.

- **Timezone disambiguation — do NOT confuse 11:00 UTC with 11:00 AM EDT.** The weekly queue slot is 7:00 AM EDT, which equals `11:00:00Z` in UTC. Existing posts that show `customScheduled` at `T11:00:00.000Z` are at the CORRECT 7 AM EDT slot; the "11" there is UTC, not local. The historical bug (2026-07-19) used `11:00 AM EDT` in LOCAL time (= `15:00Z`), which is 4 hours wrong. When you see `T11:00:00.000Z` in the existing schedule, that is the queue working as intended; do not "fix" it. (Confirmed 2026-07-24: `addToQueue` + `schedulingType: automatic` placed a post at `2026-08-27T11:00:00.000Z` = 7 AM EDT, matching the existing cadence.)

- **The `create_post` response's `dueAt` IS the authoritative scheduled time.** The mandatory post-schedule `list_posts` verification (see Cross-Channel Scheduling Sync above) is for catching CROSS-CHANNEL COLLISIONS (two slugs on the same date, or one slug on different dates across channels), NOT for re-confirming a `dueAt` value that `create_post` already returned. Do not waste a `list_posts` call merely to re-read a timestamp you already have from the creation response.

## Post-Merge GitHub Pages Rebuild Delay

After a blog post PR is merged, the public URL
(`https://ericmjl.github.io/blog/YYYY/M/d/slug/`) returns **404 for 1-5
minutes** while GitHub Pages rebuilds the site. The URL-verification
pre-check (confirm HTTP 200 against the LIVE deployed site before
scheduling) WILL fail during this window.

This is a **recurring, expected** state — not an error. Do not treat the
404 as a broken URL or a reason to abort scheduling.

**Workflow when the URL is 404 immediately after merge:**

1. Generate the social copy FIRST (linkedin_post.py, bluesky_post.py).
   These scripts read the local `contents.lr` and do NOT need the live
   URL. This uses the wait productively.
2. Determine the target scheduling date (next free weekly slot — see
   Scheduling Cadence) by calling `list_posts` on the target channels.
3. Re-check the URL with a curl/HTTP probe every ~60 seconds. GitHub
   Pages typically finishes within 2-3 minutes of the merge.
4. Once the URL returns HTTP 200, proceed to `create_post` on each
   channel with the verified URL.

**Do NOT:**
- Queue a post whose URL has not been verified as HTTP 200 against the
  live site (the hard rule still holds — wait it out).
- Abort the whole scheduling task because the URL is 404 for the first
  minute — the site just hasn't rebuilt yet.
- Burn turns re-checking in a tight loop; generate copy and find the
  target date in parallel, then re-check at ~60s intervals.

## Em-Dash Rule Extends to All Generated Content

AGENTS.md states: "I do not use em dashes (—); use commas, periods, or
separate sentences instead." This is Eric's voice rule and applies to
**ALL generated content**, not just blog post bodies and summaries:

- LinkedIn posts (linkedin_post.py output)
- BlueSky posts (bluesky_post.py output)
- Substack posts (substack_post.py output)
- Summaries (summary.py output — already documented above)

LLMs frequently emit em dashes (U+2014) in social copy even when the
prompt says not to. After generating ANY social copy, scan the output
for em dashes (—, \u2014) and replace each with a comma, period, colon,
or separate sentence before scheduling or showing it for approval. Treat
em-dash scrubbing as a mandatory post-generation step for every blogbot
text output, alongside URL-verification and tag-typo-checking.

## Learn-Anything P.S. Automation

Every LinkedIn and Substack post generated by the blogbot scripts now ends
with a P.S. promoting Eric's learn-anything retreat (co-taught with Daniel
Chen, February 2027). The P.S. has two parts:

1. **Variable bridge line** (`ps_bridge` field on the pydantic model): ONE
   sentence connecting THIS post's specific topic to the retreat's thesis
   (the skill that survives AI is the ability to walk into a foreign field
   and own it, using AI as coach, not oracle). The LLM generates this based
   on the blog post content.
2. **Constant block** (`LEARN_ANYTHING_PS_BLOCK`): "Daniel Chen and I are
   organizing a retreat on how to learn anything with AI, February 2027.
   Applications open to the waitlist first:
   https://learn-anything.nonlinearlabs.ai/"

### Where it appears

- **LinkedIn** (`linkedin_post.py`, `generate_social.py`, `apis/blogbot`):
  inserted between the ending question and the hashtags.
- **Substack** (`generate_social.py`, `apis/blogbot`): appended after the
  sign-off, separated by a `---` divider.
- **BlueSky**: no P.S. (the 283-char limit leaves no room).

### Bridge-line examples by post type (from the session that calibrated this)

- Learning/AI post: "This post is the research behind a retreat we are running."
- Technique post (Bayesian, etc.): "This came from one of my own domain jumps."
- Tools/workflow post: "Tools change; the ability to learn any field on demand does not."
- Code review/understanding post: "Understanding is the bottleneck, and the skill of crossing that gap on demand is what we built a week around."
- Fallback: "The skill that survives AI is the ability to walk into a foreign field and master it."

When composing Substack posts as the conversation agent (the PREFERRED path),
include the P.S. in the composed HTML body after the sign-off (item e in the
compose order above). Generate the bridge line to match the post's theme.

## Publishing to Substack

Substack is NOT a Buffer channel. The blogbot `substack_post.py` script only
GENERATES the copy; it does not publish. The conversation agent (glm-5.2) is
the PREFERRED path for writing Substack post bodies; the script is a fallback.

Publication: `dspn.substack.com` (confirmed). The user PUBLISHES BY HAND. The
agent's job is to put a ready-paste, fully-formatted body on the clipboard
and open the dashboard; the agent does NOT drive the Substack editor unless the
user explicitly asks. Stated 2026-07-24: "pbcopy for me please that's all I
need... just pbcopy and open dspn.substack.com's dashboard."
(Scope note 2026-09-24: hand-publish days keep that pbcopy flow; SCHEDULED
editions from the auto-trigger use the browser GOLDEN PATH below, where the
agent drives the editor to create the draft.)

### GOLDEN PATH for scheduled editions (2026-09-24): real Chrome + agent-browser draft creation

Eric, 2026-09-24: "the way to do substack is to open up real google chrome
(in my Applications folder), control it via agent-browser, and create a draft
post there." Browser-created drafts are native (banner renders, editor state
clean); schedule them afterwards via the API. Verified end-to-end 2026-09-24
with a throwaway draft: banner rendered, link live, auto-saved.

1. Chrome 136+ SILENTLY IGNORES `--remote-debugging-port` on the DEFAULT
   profile, so you cannot attach to the daily browser (Chrome 153 confirmed).
   Instead, launch the real binary with a throwaway data dir carrying a copy
   of the session cookies - his real Chrome keeps running, untouched:
   ```bash
   mkdir -p /tmp/chrome-substack-profile/Default
   cp /tmp/chrome_cookies_imm /tmp/chrome-substack-profile/Default/Cookies
   # ^ re-copy from "$HOME/Library/Application Support/Google/Chrome/Default/Cookies"
   #   if the copy is stale (values decrypt via the Chrome Safe Storage keychain
   #   item, same user, so the copied DB just works)
   (nohup '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' \
     --user-data-dir=/tmp/chrome-substack-profile --no-first-run \
     --no-default-browser-check --remote-debugging-port=9222 \
     >/tmp/chrome-substack-profile/launch.log 2>&1 &)
   curl -s http://localhost:9222/json/version   # confirm CDP is up
   ```
2. `agent-browser --cdp 9222 open 'https://dspn.substack.com/publish/post'`
   lands DIRECTLY in a fresh long-form draft (no note-composer trap), logged
   in via the copied cookies - verify the byline button reads "Eric J. Ma".
   The editor URL carries the new draft id: `/publish/post/<id>`.
3. Fill from the accessibility snapshot refs: `fill @ref "<title>"`,
   `fill @ref "<subtitle>"`, then `click @ref` the "Start writing..." body
   textbox (the ref click lands in the RIGHT contenteditable - see the
   two-contenteditable gotcha below).
4. Insert the body through the ProseMirror paste path. The command is
   `eval` (older agent-browser builds had `execute`; the blogbot docs
   previously said `execute` - that build is gone):
   ```bash
   agent-browser --cdp 9222 eval 'document.activeElement.focus(); \
     document.execCommand("insertHTML", false, "<img src=\"<banner-url>\" \
     alt=\"banner\"><p>Hello fellow datanistas,</p>...<p>Happy coding,<br>Eric</p><hr>...");'
   ```
   Single-quote the JS for bash; avoid apostrophes in the HTML (or escape
   carefully). `<br>` in the sign-off renders the two-line break that plain
   newlines collapse.
5. VERIFY (mandatory, same status as every other check):
   `eval 'JSON.stringify({imgs: document.querySelectorAll(".ProseMirror img,
   [contenteditable] img").length, links: [...document.querySelectorAll(
   ".ProseMirror a, [contenteditable] a")].map(a => a.textContent), saved:
   (document.body.innerText.match(/Saved|Saving/) || [null])[0]})'` ->
   imgs >= 1, the "this post" anchor present, saved === "Saved". PLUS
   `agent-browser --cdp 9222 screenshot <path>` and LOOK at it (banner
   actually renders, not a broken node).
6. Schedule via the API on the draft id from the editor URL:
   `substack_sync.py schedule --draft-id <id> --at <buffer dueAt> --yes`.
7. Cleanup: `agent-browser --cdp 9222 close`; `pkill -f chrome-substack-profile`.
   Throwaway test drafts: `substack_sync.py delete --draft-id <id> --yes`.

### PREFERRED WORKFLOW: compose -> pbcopy HTML -> open dashboard

The body MUST go on the clipboard as the **HTML flavor** (not plain text), so
the banner `<img>` and the "this post" hyperlink survive the paste into
Substack's ProseMirror editor. `pbcopy` alone only sets plain text, so use
osascript's HTML clipboard class:

```bash
# 1. write the composed body HTML to /tmp/substack_body.html, then:
osascript <<'APPLESCRIPT'
set the clipboard to (read POSIX file "/tmp/substack_body.html" as «class HTML»)
APPLESCRIPT
osascript -e 'clipboard info'   # verify it lists «class HTML», <N>
open https://dspn.substack.com/   # user's default browser (already logged in)
```

Compose the body HTML in this EXACT order (skipping the banner or greeting is a
recurring error the user flags every time):

a. Banner `<img src="https://ericmjl.github.io/blog/YYYY/M/d/slug/logo.webp">`
   at the TOP, before any text. ALWAYS included, never optional.
b. Greeting line on its own: "Hello fellow datanistas,"
c. The teaser body, where "this post" is hyperlinked to the blog post public
   URL (https://ericmjl.github.io/blog/YYYY/M/d/slug/, no leading zeros).
d. Sign-off: "Happy coding,<br/>Eric" (or a short theme variant).
e. P.S. block (see "Learn-Anything P.S. Automation" below): a `<hr>` separator,
   then `**P.S.** [bridge line] Daniel Chen and I are organizing a retreat on
   how to learn anything with AI, February 2027. Applications open to the
   waitlist first: https://learn-anything.nonlinearlabs.ai/`

Then hand the user the Title and Subtitle as plain text for the separate
fields; they paste the clipboard into the body and save/publish by hand. The
banner URL is the LIVE logo.webp, so the post must be merged + URL-200 first.

### TERMINAL FALLBACK when Substack rejects the formatted paste: plain text + manual punch-list

2026-08-21: the HTML-flavor clipboard paste was REJECTED by the Substack editor
mid-edit ("substack isn't allowing that either!") while patching new paragraphs
(Terrana) into an already-formatted post. When the editor refuses the formatted
paste, do NOT iterate more clipboard formats — drop straight to the terminal
fallback:

1. pbcopy the content as PLAIN TEXT (no HTML, no markdown; report word count).
2. Give a short manual-formatting punch-list: exactly which phrases to bold,
   which phrase(s) to hyperlink and to where, and the insertion point
   (e.g. "goes after the Ormoni paragraph").
3. Include the knock-on consistency edits (intro counts, closer geographic
   claims, subtitle) so the manual patch does not silently falsify the post.

Eric accepted this fallback without friction and finished the post by hand; his
frustration attaches to repeated failed format attempts, not to doing two or
three bold/link touches himself.

SUBSTACK POST TYPES — know the difference:
- "notes" = short-form (tweet-like, shown in the Substack feed). The "New post"
  button in the Substack nav opens a NOTE composer, NOT the long-form editor.
  This is a trap: clicking "New post" drops you into a note dialog when you
  want a full article.
- "posts" = long-form articles (what substack_post.py generates).

### FALLBACK: drive the editor via CDP (only if the user asks the agent to fill the editor)

Requires a debug Chrome (`--remote-debugging-port=9222 --user-data-dir=/tmp/chrome-debug-profile`, log into Substack ONCE in that profile) and the agent-browser skill. Prefer the pbcopy workflow above unless explicitly asked to drive the editor.

DIRECT URL FOR THE LONG-FORM EDITOR:
Navigate directly to `https://{publication}.substack.com/publish/post` instead
of clicking the "New post" button. This bypasses the note-composer trap. You
need the publication subdomain (e.g. `ericma.substack.com`); ask the user if
you do not know it.

LOGIN-STATE DETECTION:
- "Start your Substack" button visible = not logged in as a publication owner.
  Ask the user to sign in.
- "Dashboard" / "Profile" visible = logged in and ready to publish.

WORKFLOW:
1. Generate the Substack post copy:
   `uv run .agents/skills/blogbot/scripts/substack_post.py <blog_slug>`
2. Confirm the user is logged into Substack in the debug-Chrome window (check
   for Dashboard/Profile).
3. Navigate directly to `https://{publication}.substack.com/publish/post` (do
   NOT click "New post").
4. Fill the post in this EXACT mandatory order. Skipping the banner or the
   greeting is a recurring error the user flags every time ("like I always
   do"); follow the order literally:
   a. Title (from substack_post.py output).
   b. Subtitle (from substack_post.py output).
   c. Banner image (logo.webp) at the TOP of the body, BEFORE any text.
      ALWAYS included, never optional. Insert via the insertHTML `<img>`
      technique in the section below.
   d. Greeting line on its own: "Hello fellow datanistas,"
   e. The composed Substack post body, where the phrase "this post" is
      hyperlinked to the blog post public URL
      (https://ericmjl.github.io/blog/YYYY/M/d/slug/, no leading zeros).
   f. Sign-off: "Happy coding,\nEric" (or a short theme variant).
5. VERIFY before saving/publishing (mandatory, same status as the
   cross-channel sync check): take an agent-browser snapshot of the editor
   and confirm ALL of: (1) banner image RENDERED at the top (not a broken
   or missing node), (2) greeting line present, (3) "this post" is a live
   hyperlink. The insertHTML path can silently drop the `<img>` because the
   ProseMirror schema may reject it, so a visual check is required. Do NOT
   declare done from the command merely having run.
6. Save as draft or publish per the user's instruction.

EDITOR CONTENT-INSERTION TECHNIQUE (CONFIRMED WORKING 06-29):
The Substack body is a ProseMirror (schema-driven) editor. Do NOT type the
post character-by-character via `agent-browser type` for long-form posts,
it is prohibitively slow. Do NOT mutate the DOM directly, ProseMirror enforces
its own document model and ignores injected nodes (they vanish on the next
render). Instead, after focusing the editor, inject HTML via the command path
that ProseMirror handles like a paste:

    agent-browser --cdp 9222 eval \
      'document.querySelector("SELECTOR").focus(); \
       document.execCommand("insertHTML", false, "<p>...HTML...</p>");'

ProseMirror/TipTap/Slate all honor the insertHTML/paste command path.
(2026-09-24: the CLI command is `eval`; earlier notes said `execute`, which
the current agent-browser build rejects as an unknown command.)
Substack auto-saves the draft on insert, verify the "Saved" indicator afterward.

GOTCHA, TWO contenteditable elements: the publish page has a contenteditable
post-body editor AND a separate podcast editor, both matching
`[contenteditable]`. A bare `document.querySelector('[contenteditable]')` may
target the wrong one (the error output will echo text from the podcast editor,
revealing the mismatch). Scope the selector to the post form, and verify the
inserted text landed in the body via the snapshot before relying on it.

Banner image: the toolbar image tool opens a file dialog (no insert-by-URL),
so for a URL-based banner (logo.webp) insert an `<img>` tag through the same
insertHTML path at the top of the body instead.

## Substack Schedule Sync (Buffer ↔ Substack)

Merged from the standalone buffer-substack-sync skill (2026-09-24). The rule:
**every Buffer blog promo gets a corresponding Substack newsletter edition
scheduled at the SAME instant as the Buffer post's `dueAt`.** Buffer is the
source of truth; never move a Buffer post to match Substack. Validated
against the real calendar: editions go out the same day at ~11:00-11:03Z
(7 AM EDT), and hand-made schedules sit at exactly the Buffer `dueAt`.

Workflow:

1. Audit Buffer (see "Audit Before Queueing") and build sync units: group
   scheduled posts by `dueAt` date (LinkedIn + Bluesky mirrors = ONE unit);
   a unit is a blog promo when its text contains an
   `ericmjl.github.io/blog/YYYY/M/D/<slug>/` URL, otherwise it is an
   announcement (report, skip).
2. Audit Substack: `uv run .agents/skills/blogbot/scripts/substack_sync.py
   drafts` (scheduled + true drafts, with blog slugs extracted from draft
   bodies) and `published`. A unit is COVERED when a scheduled draft's
   `blog_slugs` contains the slug, or a published post's title matches.
3. Fill gaps: compose the edition per the "Publishing to Substack" format
   above (banner markdown image, greeting, teaser with "this post" link,
   sign-off, P.S. block), then
   `uv run .agents/skills/blogbot/scripts/substack_sync.py create --title T
   --subtitle S --body-file /tmp/buffer-substack-sync/<slug>.md
   --schedule-at <buffer dueAt ISO> --yes` (dry-run without `--yes`).
   Markdown gotcha: a plain newline inside the sign-off collapses into one
   line ("Happy coding, Eric"); end the first line with a backslash
   ("Happy coding,\") for a hard break so it renders on two lines.
   The markdown banner converts to a captionedImage node with the external
   URL intact (verified 2026-09-24), and `--schedule-at` accepts the Buffer
   `dueAt` verbatim. Observed same day: `edit_post` on Buffer rejects with
   "Post must have either text or media" unless the full text is carried
   forward, and `addToQueue` can land the same post on different dates per
   channel when one channel has an extra announcement queued; reconcile by
   editing the desynced channel to the other's date with the full text.
4. Verify: re-run `drafts`; confirm one scheduled draft per slug at the
   matching instant; hand Eric the edit URLs to eyeball before trigger time.
   Idempotency: never create a second draft for a slug that already has one.
5. Backfill: sent Buffer promos (last ~30d) with no published edition are
   MISSED editions — report only; publishing emails subscribers, Eric
   decides whether to backfill.

Authentication: Substack's password login is captcha-gated; the script uses
a session-cookie file at `~/.config/buffer-substack-sync/cookies.json`
(flat `{name: value}` dict, chmod 0600). To (re)build it: copy Chrome's
`Cookies` DB, decrypt the `substack.*` cookies with the "Chrome Safe
Storage" keychain secret (PBKDF2-SHA1 1003 iters, salt `saltysalt`, AES-128-CBC
IV=16 spaces; strip the `v10` prefix AND the 32-byte sha256(host_key) prefix
before the value; skip `v20` app-bound blobs), keeping every value out of
chat output. If `whoami` returns 401, the session expired: log into
dspn.substack.com in Chrome and re-extract.

Substack API quirks (learned 2026-09-24): list responses use the key
`posts`; `limit` must be <= 20; schedule state lives in `scheduled_at`
(`post_date` stays null until it fires); the UNFILTERED `/drafts` endpoint
returns the whole published archive oldest-first, so always use the
`filter=scheduled` / `filter=draft` forms the script wraps; `draft_body` is
omitted from list payloads (fetched per draft for slug matching);
`create_draft_from_markdown`'s response may arrive wrapped under a `draft`
key (the script unwraps it).

## Model Configuration (GLM-5.2 and oMLX Fallback)

blogbot scripts use two different code paths for LLM generation. Understanding
which path each script uses is critical for debugging model failures.

### Path 1: `_glm.py` (CORRECT — used by tags.py, summary.py, banner.py, banner_freetext.py, generate_social.py)

- Calls `litellm.completion()` directly against Z.ai's Anthropic-compatible
  coding-plan endpoint.
- Primary: `anthropic/glm-5.2` via `https://api.z.ai/api/anthropic`, key from
  `ZAI_API_KEY` env var.
- Fallback: `openai/Qwen3.36-35B-A3B-8bit` via `http://localhost:8426/v1`
  (local oMLX server), key from `BLOGBOT_API_KEY` or `~/.omlx/settings.json`.
- Has a retry-with-feedback loop (8 attempts).
- Bypasses StructuredBot's capability guard by injecting the JSON schema as
  plain text in the prompt and parsing/revalidating the model's reply.

### Path 2: `llamabot.StructuredBot` (BUGGY — used by linkedin_post.py, bluesky_post.py)

- Uses `StructuredBot(model="anthropic/glm-5.2", pydantic_model=...)` as the
  primary model.
- **KNOWN BUG:** StructuredBot rejects glm-5.2 via a client-side capability
  guard (litellm's `supports_response_schema()` returns False for model names
  not in its hardcoded known-model database). The primary path ALWAYS fails,
  so the script prints "GLM-5.2 unavailable, falling back to oMLX Qwen 3.6..."
  and tries the fallback.
- Fallback: `StructuredBot(model="openai/Qwen3.36-35B-A3B-8bit")` via
  `OPENAI_API_BASE=http://localhost:8426/v1`. This requires the local oMLX
  server running.
- **Net effect:** linkedin_post.py and bluesky_post.py are ALWAYS dependent on
  the local oMLX server. If localhost:8426 is not running, they crash with
  "Connection refused".
- **FIX (pending):** migrate these two scripts to use `_glm.py`'s
  `generate_structured()` instead of llamabot StructuredBot, just as
  tags.py/summary.py/generate_social.py already do.

### Environment Variables

- `ZAI_API_KEY`: API key for the primary GLM-5.2 endpoint (Z.ai
  Anthropic-compatible). Required for Path 1 scripts.
- `BLOGBOT_API_BASE`: Override the primary endpoint (default:
  `https://api.z.ai/api/anthropic`).
- `BLOGBOT_MODEL`: Override the primary model (default: `anthropic/glm-5.2`).
- `BLOGBOT_API_KEY`: API key for the oMLX fallback. Falls back to reading
  `~/.omlx/settings.json` if unset.

### Troubleshooting: "GLM-5.2 unavailable" then "Connection refused"

If linkedin_post.py or bluesky_post.py print "GLM-5.2 unavailable, falling
back to oMLX Qwen 3.6" and then fail with "Connection refused" to
localhost:8426:

1. The oMLX server at localhost:8426 is not running. Start it, OR
2. These scripts have a known bug (Path 2 above): they use StructuredBot which
   always rejects glm-5.2, making the oMLX fallback mandatory. The oMLX server
   is a local service that may not always be running — this is not a reliable
   dependency.
3. A Z.ai coding-plan key only works via the Anthropic-compatible endpoint
   (`https://api.z.ai/api/anthropic`); the zai/ PaaS endpoint
   (`api.z.ai/api/paas/v4`) returns "insufficient balance".

## Script Structure

Each script is a standalone PEP-723 inline-metadata script (blog-scraping
helpers are duplicated per script so each can run independently with `uv run`).

- `scripts/linkedin_post.py` - LinkedIn post generator
- `scripts/bluesky_post.py` - BlueSky post generator
- `scripts/substack_post.py` - Substack post generator
- `scripts/generate_social.py` - LinkedIn + BlueSky + Substack generator in one shot (GLM-routed)
- `scripts/substack_sync.py` - Substack draft/schedule CLI (see Substack Schedule Sync)
- `scripts/summary.py` - Summary generator
- `scripts/tags.py` - Tag generator
- `scripts/banner.py` - Banner generator (GLM prompt, sd-server image)
- `scripts/banner_freetext.py` - Same, from raw text instead of a slug
