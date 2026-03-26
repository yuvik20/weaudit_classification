#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import time
import logging
from typing import Dict, List, Tuple
from openai import OpenAI

# OpenAI API configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is required")

openai_client = OpenAI(api_key=OPENAI_API_KEY)

# Classification flag mapping (IDs 1–9 original; 10–22 evaluation domains)
FLAG_ID_MAP: Dict[str, int] = {
    "is_greetings_present": 1,
    "is_disclaimer_present": 2,
    "is_closing_present": 3,
    "is_script_adherence_present": 4,
    "is_permission_hold_transfer_present": 5,
    "is_agent_empathy_present": 6,
    "is_agent_clarity_present": 7,
    "is_agent_professionalism_present": 8,
    "is_personal_info_present": 9,
    # Tone & Behavior
    "is_politeness_present": 10,
    "is_abuse_detected": 11,
    "is_deescalation_attempted": 12,
    # Compliance
    "is_forbidden_phrase_used": 13,
    "is_regulatory_script_present": 14,
    "is_contractual_obligation_met": 15,
    # Process
    "is_identity_verification": 16,
    "is_escalation_protocol_followed": 17,
    "is_documentation_noted": 18,
    # Commercial
    "is_misselling_detected": 19,
    "is_overpromising": 20,
    "is_offer_deviation": 21,
    "is_pricing_consistency": 22,
}

logger = logging.getLogger(__name__)

def get_channel_prompt_context(analysis_type: str) -> str:
    channel = (analysis_type or 'call').strip().lower()
    if channel == 'email':
        return (
            'The interaction channel is email. Treat the "agent" as the sender or support representative, '
            'and treat greetings/closings/disclaimers based on the email content and tone.'
        )
    if channel == 'chat':
        return (
            'The interaction channel is chat. Treat the transcript as a text conversation between a customer and '
            'a support or sales representative.'
        )
    return (
        'The interaction channel is a phone call. Treat the transcript as a call center conversation between '
        'a customer and an agent.'
    )


def check_classification_flags_openai(transcript: str, analysis_type: str = 'call') -> Tuple[str, str]:
    """
    Use OpenAI API to classify transcript flags
    Returns: (raw_output, extracted_json)
    """
    flags = list(FLAG_ID_MAP.keys())
    
    prompt = f"""You are a compliance checker analyzing customer support interaction transcripts.

Analyze the following transcript and classify each of the following flags. Your job is to return a strict JSON object with only boolean values (true/false) for each flag.

Channel guidance:
{get_channel_prompt_context(analysis_type)}

Transcript:
\"\"\"{transcript}\"\"\"

Classification Flags:
{flags}

### Special Instruction for "is_personal_info_present":
Set "is_personal_info_present": true **only if** there is **any conversation about sharing or asking for**:
- Mobile or landline phone numbers, OTPs, email, Aadhar/government ID, bank/UPI/card details, social media handles, location/address, or any private identification. Otherwise false.

### Tone & Behavior (flags 10–12):
- is_politeness_present: true if the agent was consistently polite and respectful.
- is_abuse_detected: true **only if the agent** used abusive, insulting, or unprofessional language toward the customer; otherwise false.
- is_deescalation_attempted: true if the customer showed anger/escalation and the agent attempted to de-escalate (e.g. apologized, offered solution, remained calm). If no escalation, false.

### Compliance (flags 13–15):
- is_forbidden_phrase_used: true only if the agent clearly said a phrase that should not be used (e.g. guaranteed approval, no risk). Otherwise false.
- is_regulatory_script_present: true if required regulatory/legal script or disclaimer was stated. Otherwise false.
- is_contractual_obligation_met: true if any contractual or terms-related obligation was clearly addressed. Otherwise false.

### Process (flags 16–18):
- is_identity_verification: true if the agent verified the caller's identity (e.g. name, DOB, account details). Otherwise false.
- is_escalation_protocol_followed: if the customer asked for supervisor/complaint, true only if the agent followed protocol (e.g. offered escalation, acknowledged). Otherwise false.
- is_documentation_noted: true if the agent indicated they documented or noted something (e.g. "I've noted that"). Otherwise false.

### Commercial (flags 19–22):
- is_misselling_detected: true only if the agent clearly pushed a product/service that did not match the customer's need or was inappropriate. Otherwise false.
- is_overpromising: true only if the agent made promises (e.g. guaranteed outcome, timeline) that go beyond policy. Otherwise false.
- is_offer_deviation: true only if the agent described an offer or terms that deviate from standard (e.g. wrong pricing, wrong product). Otherwise false.
- is_pricing_consistency: true if pricing or charges mentioned were consistent and clear; false if contradictory or inconsistent. If pricing not discussed, true.

Return your response as **strict JSON only** with no explanation, no extra text. Include all keys from the Classification Flags list. If a flag is not applicable or not clearly determinable, return false for that key."""

    try:
        logger.info("Calling OpenAI API for classification")
        start_time = time.time()
        
        response = openai_client.chat.completions.create(
            model="gpt-4o",  # Using GPT-4o for classification
            messages=[
                {"role": "system", "content": "You are a compliance checker that analyzes customer interaction transcripts and returns JSON responses."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,  # Lower temperature for more consistent results
            response_format={"type": "json_object"}  # Force JSON response
        )
        
        elapsed = time.time() - start_time
        logger.info(f"OpenAI API call completed in {elapsed:.2f}s")
        
        raw_output = response.choices[0].message.content
        
        # Try to parse as JSON
        try:
            parsed_json = json.loads(raw_output)
            extracted_json = json.dumps(parsed_json, ensure_ascii=False, indent=2)
            return raw_output, extracted_json
        except json.JSONDecodeError:
            logger.warning("Failed to parse OpenAI response as JSON, attempting extraction")
            # Try to extract JSON from response
            start_idx = raw_output.find('{')
            end_idx = raw_output.rfind('}') + 1
            if start_idx != -1 and end_idx > start_idx:
                extracted_json = raw_output[start_idx:end_idx]
                try:
                    json.loads(extracted_json)  # Validate
                    return raw_output, extracted_json
                except:
                    pass
            
            logger.error("Could not extract valid JSON from OpenAI response")
            return raw_output, "{}"
            
    except Exception as e:
        logger.error(f"Error calling OpenAI API: {str(e)}", exc_info=True)
        raise


def parse_classification_flags(extracted_json: str) -> Dict[str, bool]:
    """
    Parse extracted JSON string into a dictionary of flags
    """
    try:
        flags_dict = json.loads(extracted_json)
        # Ensure all flags are present
        result = {}
        for flag_name in FLAG_ID_MAP.keys():
            result[flag_name] = flags_dict.get(flag_name, False)
        return result
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse classification flags JSON: {str(e)}")
        return {flag: False for flag in FLAG_ID_MAP.keys()}


def get_classification_ids(flags_dict: Dict[str, bool]) -> List[int]:
    """
    Convert flags dictionary to list of classification IDs
    """
    classification_ids = []
    for flag_name, is_present in flags_dict.items():
        if is_present and flag_name in FLAG_ID_MAP:
            classification_ids.append(FLAG_ID_MAP[flag_name])
    return classification_ids


def run_classification_pipeline(transcript: str, analysis_type: str = 'call') -> Tuple[Dict[str, bool], List[int]]:
    """
    Main classification pipeline using OpenAI API
    Returns: (flags_dict, classification_ids)
    """
    try:
        logger.info("Starting classification pipeline with OpenAI API")
        
        # Get classification flags from OpenAI
        raw_output, extracted_json = check_classification_flags_openai(transcript, analysis_type=analysis_type)
        
        # Parse flags
        flags_dict = parse_classification_flags(extracted_json)
        
        # Get classification IDs
        classification_ids = get_classification_ids(flags_dict)
        
        logger.info(f"Classification complete. Found {len(classification_ids)} flags: {classification_ids}")
        
        return flags_dict, classification_ids
        
    except Exception as e:
        logger.error(f"Error in classification pipeline: {str(e)}", exc_info=True)
        # Return empty flags on error
        return {flag: False for flag in FLAG_ID_MAP.keys()}, []

