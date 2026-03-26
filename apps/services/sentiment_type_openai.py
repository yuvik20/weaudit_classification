#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sentiment analysis using OpenAI API.
Uses the same OPENAI_API_KEY as classification. Returns (sentiment_score, sentiment_label).
Score scale: -100 (negative) to 100 (positive). Label: positive | negative | neutral.
"""
import os
import json
import logging
from typing import Tuple, Optional
from openai import OpenAI

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# Reuse same key as classification; do not require it here so pipeline can run without sentiment if key missing
openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

SENTIMENT_MODEL = os.getenv("SENTIMENT_MODEL", "gpt-4o-mini")
VALID_LABELS = {"positive", "negative", "neutral"}

logger = logging.getLogger(__name__)


def get_sentiment(transcript: str, analysis_type: str = 'call') -> Tuple[Optional[int], str]:
    """
    Analyze overall conversation sentiment from transcript using OpenAI.
    Returns: (sentiment_score, sentiment_label)
    - sentiment_score: int in [-100, 100], or None on error
    - sentiment_label: one of "positive", "negative", "neutral"
    On API or parse error, returns (None, "neutral") and logs.
    """
    if not openai_client or not transcript or not transcript.strip():
        return (None, "neutral")

    channel = (analysis_type or 'call').strip().lower()
    prompt = f"""Analyze the overall sentiment of this customer interaction transcript.
Channel: {channel}
Consider both the customer tone and the representative tone where applicable. For email, consider the sender's wording, clarity, and emotional intensity. Return a strict JSON object with exactly two keys:
- "sentiment_score": integer from -100 (very negative) to 100 (very positive). 0 = neutral.
- "sentiment_label": one of "positive", "negative", "neutral"

Interaction transcript:
\"\"\"{transcript[:12000]}\"\"\"

Return only the JSON object, no other text."""

    try:
        response = openai_client.chat.completions.create(
            model=SENTIMENT_MODEL,
            messages=[
                {"role": "system", "content": "You are a sentiment analyzer. Return only valid JSON with sentiment_score and sentiment_label."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content
        data = json.loads(raw)
        score = data.get("sentiment_score")
        label = (data.get("sentiment_label") or "neutral").strip().lower()
        if label not in VALID_LABELS:
            label = "neutral"
        if score is not None:
            try:
                score = int(score)
                score = max(-100, min(100, score))
            except (TypeError, ValueError):
                score = None
        return (score, label)
    except Exception as e:
        logger.warning(f"[Sentiment] OpenAI call failed: {e}", exc_info=False)
        return (None, "neutral")
