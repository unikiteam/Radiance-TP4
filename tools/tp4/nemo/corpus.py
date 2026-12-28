#!/usr/bin/env python3
"""Emit reproducible, synthetic EN/DE assistant responses. No input files or network."""
import itertools
import json
import random


def emit(text):
    print(text.strip() + "</s>\n")


def dumps(data, pretty=False):
    return json.dumps(data, ensure_ascii=False, indent=2 if pretty else None)


def generate():
    rng = random.Random(1209)
    tasks = [
        ("invoice", "Rechnung", "payment date", "Zahlungsdatum"),
        ("report", "Bericht", "publishing date", "Veröffentlichungsdatum"),
        ("contract", "Vertrag", "notice period", "Kündigungsfrist"),
        ("project", "Projekt", "deadline", "Abgabefrist"),
        ("delivery", "Lieferung", "shipping address", "Lieferadresse"),
        ("order", "Bestellung", "purchase price", "Kaufpreis"),
        ("appointment", "Termin", "start time", "Beginn"),
        ("spreadsheet", "Tabelle", "subtotal", "Zwischensumme"),
        ("budget", "Budget", "currency", "Währung"),
        ("account", "Konto", "balance", "Kontostand"),
        ("document", "Dokument", "revision", "Version"),
        ("application", "Antrag", "reference number", "Aktenzeichen"),
        ("ticket", "Ticket", "priority", "Priorität"),
        ("proposal", "Angebot", "discount", "Rabatt"),
        ("request", "Anfrage", "status", "Status"),
        ("meeting", "Besprechung", "attendees", "Teilnehmer"),
    ]
    cities = "München Berlin Hamburg Köln Stuttgart Leipzig Nürnberg Bremen Wien Zürich Düsseldorf Frankfurt Dresden Karlsruhe London Brussels Paris Delft Seattle Madrid".split()
    actions = "search list fetch create update validate check read summarize extract compare find filter count calculate preview".split()
    for i, ((item, de, field, key), city) in enumerate(itertools.product(tasks, cities)):
        a, b = rng.randrange(1, 200), rng.randrange(10, 500)
        date = f"202{4+i%4}-{i%12+1:02d}-{i%28+1:02d}"
        ref = f"{item[:3].upper()}-{i+1019}"
        amount = round(a * b * 0.01, 2)
        criteria = {"location": city, "date": date, "type": item, "id": ref}
        action = f"{rng.choice(actions)}_{item}s"
        emit(f"[THINK]I need to verify the {field} first. I'll look up {ref} and compare the result to the original {item}.[/THINK]\n"
             f"[TOOL_CALLS]{action}[ARGS]" + dumps({"filters": criteria, "limit": 10, "sort": "date_desc"}))
        emit(f"[THINK]Zuerst prüfe ich die Angaben für {city}. Entscheidend ist hier das Feld „{key}“.[/THINK]\n"
             f"**{de} {ref}**\n\n| Merkmal | Wert |\n| --- | --- |\n| Standort | {city} |\n| Datum | {date} |\n| Betrag | {amount:.2f} € |\n"
             f"Die Unterlagen enthalten keine eindeutige Angabe zum Feld „{key}“. Bitte prüfen Sie Seite {i%9+1} im Original.")
        emit(dumps({"name": action, "arguments": criteria, "results": [{
            "title": f"{de} {ref}", "amount": amount, "currency": "EUR",
            "source": {"file": f"{item}_{date}.pdf", "page": i%9+1},
            "properties": {field: None, "confidence": 0.87, "verified": False}
        }], "next_cursor": None, "success": True}, pretty=i%2==0))
        emit(f"Here is the calculation for **{ref}**. The quantity is {a} and each unit costs {b} cents. "
             f"That gives {a} × {b} = {a*b} cents, or €{amount:.2f} before tax. "
             f"Use the {item} dated {date} for {city} to verify the {field}.")
        emit(f"Die Rechnung lautet \\({a} \\cdot {b} = {a*b}\\). Das entspricht {amount:.2f} Euro vor Steuern. "
             "Für die Auswertung habe ich nur vollständige Einträge berücksichtigt und doppelte Ergebnisse entfernt.")
        emit(f"""The following query returns one row per location. Bind the date as a parameter.
```sql
SELECT location, COUNT(*) AS n, SUM(amount) AS total
FROM {item}s
WHERE created_at >= :since AND status <> 'cancelled'
GROUP BY location
ORDER BY total DESC LIMIT {a};
```""")
        emit(f"""Hier ist ein Beispiel mit Fehlerbehandlung.
```python
def {action}(records: list[dict], city: str = "{city}") -> list[str]:
    result = []
    for row in records:
        if row.get("location") == city and row.get("date", "") >= "{date}":
            result.append(row["id"])
    return sorted(set(result))
```""")
        emit(f"""Use the returned identifier to fetch details.
```typescript
export async function get{item.title()}(id: string) {{
  const response = await fetch('/api/v1/{item}s/' + encodeURIComponent(id));
  if (!response.ok) throw new Error(response.statusText);
  return await response.json();
}}
```""")
    for s in (
        "J'ai regroupé les résultats par date et vérifié les montants. Voici les éléments à confirmer.",
        "He revisado los documentos y ordenado los importes por fecha. Quedan dos casos pendientes.",
        "Ho verificato le date e gli importi. Ecco un riepilogo dei dati mancanti.",
        "Ik heb de bedragen gecontroleerd en de resultaten op datum gesorteerd.",
        "先检查原始文件中的日期和金额，然后按项目汇总。以下是结果。",
        "金額と日付を確認し、結果を表にまとめました。",
    ):
        emit(s)


if __name__ == "__main__":
    generate()
