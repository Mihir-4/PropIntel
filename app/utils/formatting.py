"""Number and text formatting utilities."""


def format_inr(amount: float, compact: bool = True) -> str:
    """Format as ₹1.25 Cr / ₹45.30 L / ₹12,345"""
    if amount is None or amount != amount:  # NaN check
        return "—"
    if compact:
        if amount >= 1e7:
            return f"₹{amount/1e7:.2f} Cr"
        elif amount >= 1e5:
            return f"₹{amount/1e5:.2f} L"
        else:
            return f"₹{amount:,.0f}"
    return f"₹{amount:,.0f}"


def format_pct(value: float, decimals: int = 1, signed: bool = False) -> str:
    """Format as 45.3% or +12.5%"""
    if value is None or value != value:
        return "—"
    sign = "+" if signed and value > 0 else ""
    return f"{sign}{value:.{decimals}f}%"


def format_area(sqft: float) -> str:
    """Format as 1,250 sqft"""
    if sqft is None or sqft != sqft:
        return "—"
    return f"{sqft:,.0f} sqft"


def format_count(n: int) -> str:
    """Format as 1,234"""
    return f"{n:,}"