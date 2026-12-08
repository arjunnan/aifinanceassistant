EDUCATIONAL_DISCLAIMER = (
    "\n\n---\n"
    "*Educational Disclaimer: This response provides general financial education and "
    "illustrative analysis, not personalized investment, legal, or tax advice. "
    "Consult a registered fiduciary advisor or CPA before making financial decisions.*"
)


def attach_disclaimer(text: str, enforce: bool = True) -> str:
    if not enforce:
        return text
    if "Educational Disclaimer:" in text:
        return text
    return f"{text.strip()}{EDUCATIONAL_DISCLAIMER}"