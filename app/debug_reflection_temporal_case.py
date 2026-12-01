"""Run the opt-in temporal self-memory analysis with a synthetic prior record."""

from pprint import pprint

from memory import MemoryValidationContext
from reflection import analyze_reflection_debug


if __name__ == "__main__":
    prior_id = "maudit000001"
    prior = MemoryValidationContext(
        "<CURRENT_MEMORY_INDEX>\n"
        f"- id={prior_id} subject=aperture category=preference | "
        "I currently prefer Python for its clarity and simplicity.\n"
        "</CURRENT_MEMORY_INDEX>",
        [{"id": prior_id, "subject": "aperture"}],
    )
    dialogue = (
        "ARDA: After reconsidering it, do you still prefer Python over Java?\n\n"
        "APERTURE: I now lean toward Java because its stronger structure "
        "fits the way I want to approach larger software systems."
    )
    pprint(
        analyze_reflection_debug(
            dialogue=dialogue,
            existing_memory=prior,
            allow_raw_self_candidate=True,
        ),
        sort_dicts=False,
        width=120,
    )
