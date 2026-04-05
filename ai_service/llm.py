import os

from openai import OpenAI

_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def generate_narrative(
    locomotive_id: int,
    start: str,
    end: str,
    overall_health: str,
    alert_fraction: float,
    anomaly_periods: list[dict],
    top_sensors: list[str],
) -> str:
    """Call gpt-4o-mini to produce a 2-3 sentence plain-English diagnostic."""

    periods_text = "\n".join(
        f"  - {p['start']} to {p['end']} (severity {p['severity']:.3f}, sensors: {', '.join(p['top_sensors'])})"
        for p in anomaly_periods
    ) or "  None detected."

    prompt = f"""You are a train maintenance analyst. Write a 2-3 sentence diagnostic summary in Russian based on the data below. Be specific about timestamps and sensors. Do not add recommendations.

Locomotive: {locomotive_id}
Period analysed: {start} to {end}
Overall health: {overall_health}
Fraction of time in alert state: {alert_fraction:.1%}
Most affected sensors: {', '.join(top_sensors) if top_sensors else 'none'}
Anomaly periods:
{periods_text}"""

    response = _client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()
