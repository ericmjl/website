# /// script
# requires-python = ">=3.11"
# dependencies = ["llamabot", "pydantic", "python-dotenv"]
# ///
# ruff: noqa: E501
"""
Generate LinkedIn + BlueSky posts for a blog post, using the same
battle-tested prompts/models as the apis/blogbot FastAPI app, but routed
through Z.ai's GLM models instead of OpenAI.

Outputs a single JSON object on stdout:
    {"slug", "title", "url", "linkedin", "bluesky", "substack"}

Usage:
    uv run generate_social.py <blog_slug>

Configuration (read from .env or the environment):
    ZAI_API_KEY       (required) your Z.ai API key (coding plan or PaaS)
    BLOGBOT_MODEL     (optional) litellm model string, defaults to anthropic/glm-5.2
    BLOGBOT_API_BASE  (optional) defaults to https://api.z.ai/api/anthropic
                      (the Anthropic-compatible coding-plan endpoint)
"""

import json
import re
import sys
from pathlib import Path
from typing import List, Optional

from _glm import generate_structured
from dotenv import load_dotenv
from llamabot.prompt_manager import prompt
from pydantic import BaseModel, Field, model_validator

load_dotenv()

# LinkedIn length budget. The assembled LinkedIn post (hook, authority
# elements, main content, call to action, ending question, P.S., hashtags,
# separators and URL) must be at most LINKEDIN_MAX_CHARS characters. The
# per-section caps below sum, with separators, to about 2,700 characters, so
# the model writes succinctly and still has room for the URL.
LINKEDIN_MAX_CHARS = 3000
LINKEDIN_HOOK_LINE1_MAX = 60
LINKEDIN_HOOK_LINE2_MAX = 90
LINKEDIN_HOOK_LINE3_MAX = 110
LINKEDIN_AUTHORITY_MAX_ITEMS = 1
LINKEDIN_AUTHORITY_CONTENT_MAX = 300
LINKEDIN_AUTHORITY_EXAMPLE_MAX = 200
LINKEDIN_MAIN_MAX_ITEMS = 3
LINKEDIN_MAIN_SECTION_MAX = 320
LINKEDIN_CTA_MAX = 220
LINKEDIN_ENDING_QUESTION_MAX = 140
LINKEDIN_PS_BRIDGE_MAX = 140
LINKEDIN_HASHTAGS_MAX = 80

LEARN_ANYTHING_PS_BLOCK = (
    "Daniel Chen and I are running our first retreat on how to learn "
    "anything with AI in February 2027. Admission is now closed, but you "
    "can leave your email to hear more about it once the first retreat is "
    "done: https://learn-anything.nonlinearlabs.ai/"
)


# ---------------------------------------------------------------------------
# Prompts (duplicated verbatim from apis/blogbot/prompts.py)
# ---------------------------------------------------------------------------


@prompt(role="system")
def socialbot_sysprompt():
    """You are an expert blogger and social media manager.

    You are given a blog post for which to write a social media post.

    Notes:

    - First person, humble, and inviting.
    - Keep it short and concise.
    - Always include the URL of the blog post in the social media post.
    - The #1 purpose of this post is to get the reader to CLICK THROUGH to the
      blog post. Every line should pull them toward the click.
    - Open with the reader's PAIN, not with "I wrote about..." or "In this
      post, I..." Make them feel "this is about ME."
    - Sell the OUTCOME (what changes for the reader), not the MECHANISM (what
      technique you used). Translate every technical term into a reader-felt
      benefit. "Your pipeline handles messy data without you touching it"
      beats "Student-t likelihood."
    - Use ONE rhetorical question placed right after the concrete proof to
      make the reader self-insert: "How would you feel about [new way]
      instead of [old pain]?" Keep it to one sentence.
    """


@prompt(role="user")
def compose_linkedin_post(text, url):
    """This is a blog post that I just wrote.

        {{ text }}

    It came from the following url: {{ url }}.

    Please compose for me a LinkedIn post that follows the provided JSON structure.

    The ps_bridge field: write ONE sentence connecting this post's specific
    topic to the learn-anything retreat thesis (the skill that survives AI
    is the ability to walk into a foreign field and own it). Do NOT mention
    the retreat details or URL in ps_bridge; those are appended automatically.

    HARD LENGTH BUDGET: the assembled LinkedIn post, including the P.S.,
    the URL, the hashtags and all blank lines, must be 3000 characters or
    fewer. Section caps: hook lines 60 / 90 / 110 characters; at most 1
    authority element (content 300, example 200); 1 to 3 main content
    sections of at most 320 characters each; call to action 220; ending
    question 140; ps_bridge 140; hashtags 80 in total. Aim for about 2500
    characters overall. Be succinct: pick the few points that earn a click
    rather than summarising the whole post.
    """


@prompt(role="user")
def compose_bluesky_post(text, url):
    """This is a blog post that I just wrote:

        {{ text }}

    It came from the following url: {{ url }}.

    Please compose for me a BlueSky post
    that entices my followers on BlueSky to read it.
    Open with the reader's pain or a stark benefit claim, not with "I wrote about..."
    Sell the outcome, not the mechanism (no jargon).
    Place ONE rhetorical question right after the concrete proof:
    "How would you feel about [new way] instead of [old pain]?"
    Ensure that there is a call to action to interact with the post after reading it,
    such as reposting, commenting, or sharing it with others.
    Choose up to 2 lowercase hashtags and place them in the 'hashtags' field.
    Do NOT also write hashtags inline in the body; they are appended
    automatically from the field.
    DO NOT include the URL in your response - it will be added automatically at the end.
    Also ensure that it is written in first-person, humble, and inviting tone.

    HARD LENGTH BUDGET: the JOINED text of strong_hook + clear_stance +
    value_delivery + call_to_action + hashtags (everything EXCEPT the url)
    must total 280 characters or fewer, spaces included. This is a hard cap.
    If your draft is longer, cut words until it fits; aim for ~250.
    """


@prompt(role="user")
def compose_substack_post(text, title, url):
    """This is a blog post titled "{{ title }}":

        {{ text }}

    It came from the following url: {{ url }}.

    Please compose a Substack newsletter post that condenses the blog post
    for my email subscribers. The #1 purpose is to get them to click through
    to the full post.

    Structure:
    - Open with the reader's PAIN: what problem are they living with right now?
      Do NOT open with "I wrote about..." or "In this post..."
    - Deliver the key benefit with ONE concrete proof point (a number, a result,
      a before/after contrast).
    - Place ONE rhetorical question right after the proof: "How would you feel
      about [new way] instead of [old pain]?" Keep it to one sentence.
    - Close by pointing readers to "this post" (write it literally as the
      phrase "this post") for the full details — the hyperlink will be added
      automatically.
    - Sell the OUTCOME (what changes for the reader), not the MECHANISM.
      Translate every technical term into a reader-felt benefit.
    - Write in first person, conversational, like writing to a colleague.
    - 300-500 words.
    - End with a themed sign-off (e.g. "Happy modeling, Eric").

    The ps_bridge field: write ONE sentence connecting this post's specific
    topic to the learn-anything retreat thesis (the skill that survives AI
    is the ability to walk into a foreign field and own it). Do NOT mention
    the retreat details or URL in ps_bridge; those are appended automatically.
    """


# ---------------------------------------------------------------------------
# Models (duplicated verbatim from apis/blogbot/models.py)
# ---------------------------------------------------------------------------


class LinkedInPostSection(BaseModel):
    content: str = Field(
        ...,
        description=(
            "The content of a section in the LinkedIn post. At most 320 "
            "characters: make one point in one to three short sentences."
        ),
        max_length=LINKEDIN_MAIN_SECTION_MAX,
    )
    section_type: Optional[str] = Field(
        None, description="Type: story, insight, lesson, example"
    )


class LinkedInHook(BaseModel):
    line1: str = Field(
        ...,
        description=(
            "Context-Lean Setup: Start with as little context as possible. "
            "Jump straight into the reader's pain or a stark benefit claim. "
            "Do NOT open with 'I wrote about...' or 'In this post...' "
            "Make them feel 'this is about ME.' "
            "Should be 60 characters or less for maximum impact."
        ),
        max_length=LINKEDIN_HOOK_LINE1_MAX,
    )
    line2: str = Field(
        ...,
        description=(
            "Scroll-Stop Interjection: Use a bold, surprising, or emotionally charged statement "
            "that interrupts scrolling. Name what hurts or what's at stake for the reader. "
            "Could be a shocking fact, strong opinion, or unexpected insight. "
            "Jolt the viewer out of autopilot and make them pay attention. "
            "At most 90 characters."
        ),
        max_length=LINKEDIN_HOOK_LINE2_MAX,
    )
    line3: str = Field(
        ...,
        description=(
            "Curiosity Gap: Create a gap between what the viewer knows and wants to know. "
            "Tease an answer, reveal, or transformation without giving it away. "
            "Compel the viewer to click 'see more' to satisfy their curiosity. "
            "At most 110 characters."
        ),
        max_length=LINKEDIN_HOOK_LINE3_MAX,
    )


class LinkedInAuthorityElement(BaseModel):
    story_type: str = Field(
        ..., description="Type: personal_story, lesson_learned, failure, success"
    )
    content: str = Field(
        ...,
        description="The authority-building content. At most 300 characters.",
        max_length=LINKEDIN_AUTHORITY_CONTENT_MAX,
    )
    specific_example: Optional[str] = Field(
        None,
        description=(
            "Concrete example demonstrating expertise. At most 200 characters."
        ),
        max_length=LINKEDIN_AUTHORITY_EXAMPLE_MAX,
    )


class LinkedInPost(BaseModel):
    hook: LinkedInHook = Field(
        ..., description="Three-line hook following the 3-Line Hack strategy"
    )
    authority_elements: List[LinkedInAuthorityElement] = Field(
        default_factory=list,
        description=(
            "Personal stories, lessons, or insights that build authority and "
            "trust. At most 1 element; leave the list empty if none is needed."
        ),
        max_length=LINKEDIN_AUTHORITY_MAX_ITEMS,
    )
    main_content: List[LinkedInPostSection] = Field(
        ...,
        description=(
            "The meat of the content, broken into digestible sections. "
            "Use 1 to 3 sections, each at most 320 characters. Do not "
            "summarise every part of the blog post; pick the points that "
            "make the reader want to click through."
        ),
        min_length=1,
        max_length=LINKEDIN_MAIN_MAX_ITEMS,
    )
    call_to_action: str = Field(
        ...,
        description=(
            "Call to action that proposes a plausible next step for the reader. "
            "Match the ask to what they can actually do: for lab scientists, "
            "'send this to your biostatistics core' or 'raise it at your next methods meeting' "
            "is more plausible than 'code it yourself.' "
            "Always include the blog post URL. At most 220 characters."
        ),
        max_length=LINKEDIN_CTA_MAX,
    )
    ending_question: str = Field(
        ...,
        description=(
            "Specific question designed to generate thoughtful comments and "
            "discussion. One sentence, at most 140 characters."
        ),
        max_length=LINKEDIN_ENDING_QUESTION_MAX,
    )
    ps_bridge: str = Field(
        ...,
        description=(
            "ONE sentence that bridges this post's specific topic to the "
            "thesis of a retreat Eric is co-teaching: the skill that survives "
            "AI is the ability to walk into a foreign field and own it, using "
            "AI as coach, not oracle. Connect the post's theme to that thesis. "
            "Do NOT mention retreat details or the URL here; those are appended "
            "automatically. Examples: (a) learning/AI post: 'This post is the "
            "research behind a retreat we are running.' (b) technique post: "
            "'This came from one of my own domain jumps.' (c) tools post: "
            "'Tools change; the ability to learn any field on demand does not.' "
            "(d) fallback: 'The skill that survives AI is the ability to walk "
            "into a foreign field and master it.' At most 140 characters."
        ),
        max_length=LINKEDIN_PS_BRIDGE_MAX,
    )
    hashtags: List[str] = Field(
        ...,
        max_length=5,
        description=(
            "List of relevant hashtags, including some outside main niche if valuable. "
            "They should always begin with '#'."
        ),
    )
    engagement_intent: str = Field(
        default="relationship_building",
        description="Primary intent: relationship_building, community_discussion, authority_demonstration",
    )

    @model_validator(mode="after")
    def validate_content(self):
        for hashtag in self.hashtags:
            if not hashtag.startswith("#"):
                raise ValueError(f"Hashtag '{hashtag}' must start with '#'.")
        if len(self.hook.line1) > 60:
            raise ValueError("Hook line 1 should be punchy and under 60 characters")
        for element in self.authority_elements:
            if (
                element.story_type in ["lesson_learned", "failure", "success"]
                and not element.specific_example
            ):
                raise ValueError(
                    f"Authority element of type '{element.story_type}' should include specific example"
                )
        hashtags_text = " ".join(hashtag.lower() for hashtag in self.hashtags)
        if len(hashtags_text) > LINKEDIN_HASHTAGS_MAX:
            raise ValueError(
                f"Hashtags total {len(hashtags_text)} characters; "
                f"they must total at most {LINKEDIN_HASHTAGS_MAX}."
            )
        assembled = self.format_post()
        if len(assembled) > LINKEDIN_MAX_CHARS:
            breakdown = ", ".join(
                f"{name}={length}" for name, length in self.section_lengths().items()
            )
            raise ValueError(
                f"Assembled LinkedIn post is {len(assembled)} characters; "
                f"it must be at most {LINKEDIN_MAX_CHARS}. Section lengths: "
                f"{breakdown}. Shorten the longest sections."
            )
        return self

    def section_lengths(self) -> dict:
        """Character length of each assembled LinkedIn section."""
        authority = sum(
            len(e.content) + (len(e.specific_example) if e.specific_example else 0)
            for e in self.authority_elements
        )
        return {
            "hook": sum(
                len(line)
                for line in (self.hook.line1, self.hook.line2, self.hook.line3)
            ),
            "authority_elements": authority,
            "main_content": sum(len(s.content) for s in self.main_content),
            "call_to_action": len(self.call_to_action),
            "ending_question": len(self.ending_question),
            "ps": len(f"P.S. {self.ps_bridge} {LEARN_ANYTHING_PS_BLOCK}"),
            "hashtags": len(" ".join(hashtag.lower() for hashtag in self.hashtags)),
        }

    def format_post(self) -> str:
        post_content = f"{self.hook.line1}\n{self.hook.line2}\n{self.hook.line3}\n\n"
        for element in self.authority_elements:
            post_content += f"{element.content}\n\n"
            if element.specific_example:
                post_content += f"{element.specific_example}\n\n"
        for section in self.main_content:
            post_content += f"{section.content}\n\n"
        post_content += f"{self.call_to_action}\n\n"
        post_content += f"{self.ending_question}\n\n"
        post_content += f"P.S. {self.ps_bridge} {LEARN_ANYTHING_PS_BLOCK}\n\n"
        post_content += " ".join([hashtag.lower() for hashtag in self.hashtags])
        return post_content


class BlueSkyPost(BaseModel):
    strong_hook: str = Field(
        ...,
        description=(
            "Context-Lean Setup: Open with the reader's PAIN or a stark benefit claim, "
            "not with 'I wrote about...' Make them feel 'this is about ME.' "
            "Use a bold, surprising, or emotionally charged statement that interrupts scrolling. "
            "Create immediate curiosity gap - tease value without revealing everything. "
            "Avoid bland intros and long-winded setups."
        ),
    )
    clear_stance: str = Field(
        ...,
        description=(
            "A direct, clear stance or unique insight. Don't be afraid to be bold or controversial. "
            "Avoid too much nuance - clarity and conviction get noticed."
        ),
    )
    value_delivery: str = Field(
        ...,
        description=(
            "Deliver value by selling the OUTCOME (what changes for the reader), "
            "not the mechanism (what technique you used). Translate technical terms "
            "into reader-felt benefits. Use specific numbers for credibility. "
            "Should teach something or evoke feeling."
        ),
    )
    call_to_action: Optional[str] = Field(
        None,
        description=(
            "Optional engaging call to action or thought-provoking line. "
            "Examples: 'Agree or disagree?' 'What's your take?' or a memorable punchline. "
            "Do not include URL!"
        ),
    )
    hashtags: List[str] = Field(
        ...,
        max_items=2,
        description="A list of hashtags (max 2) to be included in the BlueSky post",
    )
    url: str = Field(
        ..., description="The URL to click on for more information. Just the raw URL."
    )
    post_intent: str = Field(
        default="value_delivery",
        description="Primary intent: value_delivery, emotion, entertainment, controversy",
    )
    authenticity_check: bool = Field(
        default=True,
        description="Confirms this represents genuine beliefs and authentic voice",
    )

    @model_validator(mode="after")
    def validate_content(self):
        errors = []
        if len(self.hashtags) > 2:
            errors.append("BlueSky post can have a maximum of 2 hashtags.")
        for hashtag in self.hashtags:
            if not hashtag.startswith("#"):
                errors.append(f"Hashtag '{hashtag}' must start with '#.'")
        total_content = self.format_post(with_url=False)
        if len(total_content) > 283:
            errors.append(
                "Total content must be 283 characters or less (excluding URL to account for buff.ly link shortening)."
            )
        if len(total_content) < 100:
            errors.append("Total content must be at least 100 characters for impact.")
        if self.call_to_action and self.url in self.call_to_action:
            errors.append("URL should not be present in the call to action.")
        if not self.url.startswith("http://") and not self.url.startswith("https://"):
            errors.append("URL must start with 'http://' or 'https://'.")
        weak_openers = [
            "ever wondered",
            "have you ever",
            "i think that",
            "maybe we should",
        ]
        if any(opener in self.strong_hook.lower() for opener in weak_openers):
            errors.append(
                "Hook should be bold and direct, avoid weak openers like 'Ever wondered...'"
            )
        if len(self.clear_stance.split()) > 30:
            errors.append(
                "Clear stance should be concise - under 30 words for maximum impact"
            )
        if not self.authenticity_check:
            errors.append("Post must represent authentic beliefs and voice")
        if errors:
            raise ValueError(", ".join(errors))
        return self

    def format_post(self, with_url: bool = True) -> str:
        parts = [
            _strip_inline_hashtags(self.strong_hook),
            _strip_inline_hashtags(self.clear_stance),
            _strip_inline_hashtags(self.value_delivery),
        ]
        if self.call_to_action:
            parts.append(_strip_inline_hashtags(self.call_to_action))
        post_content = " ".join(p for p in parts if p)
        if with_url:
            post_content += f" {self.url}"
        post_content += f" {' '.join(self.hashtags)}"
        return post_content


class SubstackPost(BaseModel):
    subtitle: str = Field(
        ...,
        description=(
            "A punchy subtitle that complements the blog title. "
            "Hint at the benefit or create a curiosity gap. "
            "Should make the reader want to open the email."
        ),
    )
    greeting: str = Field(
        default="Hello fellow datanistas,",
        description="The standard greeting. Usually 'Hello fellow datanistas,'",
    )
    body: str = Field(
        ...,
        description=(
            "The Substack body (300-500 words). A condensed, click-worthy version "
            "of the blog post. Open with the reader's PAIN (what problem are they "
            "living with?). Deliver the key benefit with ONE concrete proof point "
            "(a number, a result). Place ONE rhetorical question right after the "
            "proof: 'How would you feel about [new way] instead of [old pain]?' "
            "Close by pointing readers to 'this post' for the full details. "
            "Sell the OUTCOME, not the mechanism. Translate jargon into "
            "reader-felt benefits. First person, conversational, like writing "
            "to a colleague."
        ),
    )
    signoff: str = Field(
        ...,
        description=(
            "Themed sign-off. Default: 'Happy coding, Eric'. "
            "Vary based on topic (e.g. 'Happy modeling, Eric')."
        ),
    )
    ps_bridge: str = Field(
        ...,
        description=(
            "ONE sentence bridging this post's specific topic to the thesis "
            "of a retreat Eric is co-teaching: the skill that survives AI is "
            "the ability to walk into a foreign field and own it, using AI as "
            "coach, not oracle. Connect the post's theme to that thesis. Do "
            "NOT mention retreat details or the URL here; those are appended "
            "automatically. Examples: (a) learning/AI post: 'This post is the "
            "research behind a retreat we are running.' (b) technique post: "
            "'This came from one of my own domain jumps.' (c) tools post: "
            "'Tools change; the ability to learn any field on demand does not.' "
            "(d) fallback: 'The skill that survives AI is the ability to walk "
            "into a foreign field and master it.'"
        ),
    )

    def format_post(self, title: str, url: str) -> str:
        """Format the full Substack post, wrapping 'this post' in a hyperlink."""
        body = self.body.replace("this post", f"[this post]({url})")
        ps = f"**P.S.** {self.ps_bridge} {LEARN_ANYTHING_PS_BLOCK}"
        return (
            f"# {title}\n\n## {self.subtitle}\n\n"
            f"{self.greeting}\n\n{body}\n\n{self.signoff}\n\n---\n\n{ps}"
        )


# ---------------------------------------------------------------------------


def find_repo_root() -> Path:
    current = Path(__file__).parent
    while current != current.parent:
        if (current / ".git").exists():
            return current
        current = current.parent
    return Path.cwd()


def parse_contents_lr(file_path: Path) -> dict:
    content = file_path.read_text()
    fields: dict = {}
    current_field = None
    current_value: list[str] = []

    for line in content.split("\n"):
        if line == "---":
            if current_field and current_value:
                fields[current_field] = "\n".join(current_value).strip()
            current_field = None
            current_value = []
        elif current_field is None and ":" in line:
            field_name, field_value = line.split(":", 1)
            field_name = field_name.strip()
            field_value = field_value.strip()
            if field_value:
                fields[field_name] = field_value
            else:
                current_field = field_name
        elif current_field:
            current_value.append(line)

    if current_field and current_value:
        fields[current_field] = "\n".join(current_value).strip()

    return fields


def get_local_blog_post(slug: str) -> dict:
    repo_root = find_repo_root()
    blog_path = repo_root / "content" / "blog" / slug / "contents.lr"
    if not blog_path.exists():
        raise FileNotFoundError(f"Blog post not found: {blog_path}")
    fields = parse_contents_lr(blog_path)
    return {
        "title": fields.get("title", ""),
        "body": fields.get("body", ""),
        "pub_date": fields.get("pub_date", ""),
        "slug": slug,
    }


def build_public_url(pub_date: str, slug: str) -> str:
    if not pub_date:
        return f"https://ericmjl.github.io/blog/{slug}/"
    y, m, d = pub_date.split("-")
    return f"https://ericmjl.github.io/blog/{y}/{m.lstrip('0')}/{d.lstrip('0')}/{slug}/"


# Stops before trailing sentence punctuation so "URL." keeps its period.
_BLOG_URL_RE = re.compile(r"https?://\S*github\.io/\S*?(?=[\s.,;:!?)\]\}]|$)")


def enforce_blog_url(text: str, canonical_url: str) -> str:
    """Guarantee the LinkedIn body carries the canonical blog URL.

    GLM sometimes transcribes the URL with a typo (e.g. ericmzl vs ericmjl).
    This guard normalizes any blog (github.io) URL the model wrote to the
    canonical one IN PLACE (preserving surrounding prose), and appends the
    canonical URL if the model omitted it. Non-github.io URLs (e.g. a
    collaborator's LinkedIn) are left intact. Prompts are suggestions; this is
    the guarantee.
    """
    normalized = _BLOG_URL_RE.sub(canonical_url, text)
    if canonical_url not in normalized:
        normalized = f"{normalized.rstrip()}\n\n{canonical_url}"
    return normalized


_HASHTAG_RE = re.compile(r"#[A-Za-z0-9_]+")


def _strip_inline_hashtags(s: str) -> str:
    """Remove inline #hashtags from a BlueSky body field so they don't
    duplicate the `hashtags` field that format_post appends. The BlueSky
    prompt used to ask for inline hashtags while the schema also appended
    them, producing '#llm #mlops ... #llm #mlops'. Collapses leftover
    double spaces and returns '' if the field was only hashtags."""
    cleaned = _HASHTAG_RE.sub("", s)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


# ---------------------------------------------------------------------------
# GLM-backed structured generation: delegated to the shared _glm helper
# (scripts/_glm.py). The previous inline generate_structured had a control-flow
# bug (unconditional `break` at the try/else and after the oMLX fallback exited
# the loop BEFORE the validate/return lines, so the success path was unreachable
# and the function always raised RuntimeError). _glm.generate_structured fixes
# the flow and is shared with summary.py / tags.py.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Please provide a blog slug."}))
        sys.exit(1)

    slug = sys.argv[1]
    try:
        post = get_local_blog_post(slug)
    except FileNotFoundError as exc:
        print(json.dumps({"error": str(exc)}))
        sys.exit(1)

    url = build_public_url(post["pub_date"], slug)
    body = post["body"]

    linkedin_post = generate_structured(
        compose_linkedin_post(body, url).content,
        LinkedInPost,
        socialbot_sysprompt().content,
    )
    linkedin_text = enforce_blog_url(linkedin_post.format_post(), url)
    if len(linkedin_text) > LINKEDIN_MAX_CHARS:
        print(
            json.dumps(
                {
                    "error": (
                        f"LinkedIn post is {len(linkedin_text)} characters "
                        f"after URL enforcement; limit is "
                        f"{LINKEDIN_MAX_CHARS}."
                    )
                }
            )
        )
        sys.exit(1)
    print(
        "LinkedIn section lengths: "
        + json.dumps(
            {
                **linkedin_post.section_lengths(),
                "total": len(linkedin_text),
            }
        ),
        file=sys.stderr,
    )

    bluesky_post = generate_structured(
        compose_bluesky_post(body, url).content,
        BlueSkyPost,
        socialbot_sysprompt().content,
    )
    bluesky_text = bluesky_post.format_post()

    substack_post = generate_structured(
        compose_substack_post(body, post["title"], url).content,
        SubstackPost,
        socialbot_sysprompt().content,
    )
    substack_text = substack_post.format_post(post["title"], url)

    print(
        json.dumps(
            {
                "slug": slug,
                "title": post["title"],
                "url": url,
                "linkedin": linkedin_text,
                "bluesky": bluesky_text,
                "substack": substack_text,
            }
        )
    )


if __name__ == "__main__":
    main()
