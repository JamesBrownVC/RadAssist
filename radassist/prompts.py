"""
Versioned prompt templates for LLM extraction.

Every prompt is stored as a named, versioned template so that audit records
can reference *exactly* which instructions the LLM was given.

Usage:
    from radassist.prompts import EXTRACTION_V1

    rendered = EXTRACTION_V1.render(report_text="Patient presents with...")
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from string import Template


@dataclass(frozen=True)
class PromptTemplate:
    """An immutable, versioned prompt template.

    Uses Python's ``string.Template`` syntax (``$variable``) for interpolation.
    """

    version: str
    name: str
    template: str
    created: str  # ISO date string

    def render(self, **kwargs: str) -> str:
        """Render the template with the given variables.

        Args:
            **kwargs: Template variable substitutions.

        Returns:
            Fully rendered prompt string.
        """
        return Template(self.template).safe_substitute(**kwargs)


# ---------------------------------------------------------------------------
# Prompt versions
# ---------------------------------------------------------------------------

EXTRACTION_V1 = PromptTemplate(
    version="1.0",
    name="lesion_extraction",
    template=(
        "Extract measurable lesions from this report.\n"
        "Extract ONLY lesions explicitly labeled as F1, F2, F3, etc.\n"
        "Ignore lymph nodes not labeled.\n"
        "Ignore values in parentheses after 'anterior'.\n"
        "Ignore prior measurements.\n\n"
        "Report:\n$report_text"
    ),
    created="2026-02-28",
)

EXTRACTION_V2 = PromptTemplate(
    version="2.0",
    name="lesion_extraction_with_non_target",
    template=(
        "Extract measurable lesions from this radiology report.\n\n"
        "INSTRUCTIONS:\n"
        "1. Extract ONLY lesions explicitly labeled as F1, F2, F3, etc.\n"
        "2. Ignore lymph nodes not labeled.\n"
        "3. Ignore values in parentheses after 'anterior'.\n"
        "4. Ignore prior measurements — only extract CURRENT measurements.\n"
        "5. Determine if there is unequivocal progression of any non-target\n"
        "   lesions (e.g., 'significant increase in pleural effusion',\n"
        "   'new bony metastases'). Set non_target_progression to true ONLY\n"
        "   if the report explicitly describes unequivocal non-target worsening.\n\n"
        "Report:\n$report_text"
    ),
    created="2026-03-01",
)

# Currently active prompt
ACTIVE_EXTRACTION_PROMPT = EXTRACTION_V2
