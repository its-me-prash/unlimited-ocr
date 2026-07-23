# Lokaler Betrieb — Leitfaden für vertrauliche Dokumente

Dieses Repo wird für die OCR-Rekonstruktion vertraulicher, gescannter PDFs genutzt.
Grundregel: **Dokumente, Bilder und OCR-Ergebnisse verlassen niemals die Maschine.**
Einziger erlaubter Netzwerkzugriff ist der einmalige Modell-Download bei der Einrichtung
(dabei fliessen keine Dokumentdaten).

## 1. Bewertung der Upstream-Empfehlungen

Der Upstream (Baidu Unlimited-OCR) empfiehlt mehrere Wege. Bewertung nach dem
Kriterium „lokal & dicht":

| Upstream-Empfehlung | Was es ist | Bleibt alles lokal? | Entscheid |
|---|---|---|---|
| **SGLang + `infer.py`** | Lokaler Inferenz-Server + Batch-Skript (Bilder & PDF) | Ja — nach Härtung in diesem Fork (Loopback-Bind, Proxy-ignorierend, Offline-Default) | ✅ **Standardweg** |
| **Transformers** (`model.infer` / `infer_multi`) | Direkte lokale Inferenz ohne Server | Ja — aber `trust_remote_code=True` führt Code aus dem Modell-Repo aus; Modell lokal ablegen und Stand einmal prüfen | ✅ Zweitweg für Einzelbilder/Tests |
| **vLLM** (Docker-Images `vllm/vllm-openai:unlimited-ocr`) | Lokaler Server, alternative Runtime | Ja — `docker pull` ist ein einmaliger externer Bezug ohne Dokumentdaten; Server ebenfalls nur an `127.0.0.1` binden | ⚠️ Option, falls das SGLang-Wheel nicht passt |
| **Baidu Cloud OCR** | Gehostete Cloud-API | **Nein — Dokumente werden hochgeladen** | ❌ Nicht verwenden |
| **Hugging Face Spaces Demo** | Web-Demo im Browser | **Nein — Upload zu Hugging Face** | ❌ Nicht verwenden |
| **ModelScope** | Alternativer Modell-Mirror | Nur Download-Quelle, keine Inferenz | ⚠️ Nur für den einmaligen Modellbezug |
| **ms-swift Training** | Fine-tuning-Support | Für reinen OCR-Betrieb nicht nötig | ➖ Nicht benötigt |

## 2. Einmalige Einrichtung (online, ohne Dokumentdaten)

Auf einer Maschine mit Internetzugang, **bevor** vertrauliche Dokumente ins Spiel kommen:

```shell
# Umgebung
uv venv --python 3.12
source .venv/bin/activate
uv pip install wheel/sglang-0.0.0.dev11416+g92e8bb79e-py3-none-any.whl
uv pip install kernels==0.11.7 pymupdf==1.27.2.2

# Modell einmalig lokal ablegen (danach nie wieder online nötig)
hf download baidu/Unlimited-OCR --local-dir ./models/Unlimited-OCR
```

Danach kann die Maschine für den OCR-Betrieb komplett offline sein.

## 3. Regelbetrieb: PDF-Scan-Rekonstruktion (strikt offline)

```shell
python infer.py \
    --pdf ./scans/dokument.pdf \
    --model_dir ./models/Unlimited-OCR \
    --output_dir ./outputs \
    --concurrency 8
```

Ergebnis in `./outputs/`:
- `dokument_page_0001.md`, `dokument_page_0002.md`, … (pro Seite)
- `dokument.md` — **rekonstruiertes Gesamtdokument** in Seitenreihenfolge

Was `infer.py` in diesem Fork garantiert:
- **Offline ist Standard.** Ohne lokales `--model_dir` bricht das Skript mit Anleitung ab,
  statt still etwas herunterzuladen. Nur `--allow_download` erlaubt den einmaligen Bezug.
- Der SGLang-Server erbt `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, Telemetrie aus,
  und **keine Proxy-Variablen** — er kann nicht nach aussen telefonieren.
- Server bindet nur an `127.0.0.1` — nicht aus dem Netzwerk erreichbar.
- Die Client-Requests ignorieren `HTTP(S)_PROXY` (`trust_env=False`) — Bild-Payloads
  können nicht über einen externen Proxy laufen.
- Konvertierte Seitenbilder in `/tmp` werden nach dem Lauf **gelöscht** (sie enthalten
  den Dokumentinhalt).

## 4. Betrieb ohne GPU — läuft auf jedem Laptop

Das Unlimited-OCR-Modell selbst braucht zwingend eine NVIDIA-GPU. Für Maschinen ohne
GPU liegt `ocr_cpu.py` bei: gleiche Bedienung, gleiche Ausgabe-Struktur (Seiten-Dateien
plus Gesamtdokument), gleiche Datenhygiene (Temp-Bilder werden gelöscht) — aber mit
**Tesseract** als Engine. Das Skript hat **keinerlei Netzwerk-Code** (nicht einmal eine
HTTP-Bibliothek wird importiert) und läuft auf beliebig schwacher Hardware.

Einmalige Einrichtung (danach komplett offline):
```shell
sudo apt install tesseract-ocr tesseract-ocr-deu   # Engine + Deutsch
uv pip install pymupdf pytesseract Pillow
```

Nutzung (identisch zu `infer.py`):
```shell
python ocr_cpu.py --pdf ./scans/dokument.pdf --output_dir ./outputs --lang deu+eng
```

Ehrlicher Qualitätsvergleich:

| Kriterium | Unlimited-OCR (GPU) | `ocr_cpu.py` (Tesseract) |
|---|---|---|
| Sauber gedruckter Text | Exzellent | Gut |
| Tabellen/Layout als Markdown | Ja, strukturiert | Nein — nur Fliesstext in Lesereihenfolge |
| Handschrift, Stempel | Brauchbar | Schwach |
| Schiefe/schlechte Scans | Robust | Empfindlich (vorher gerade scannen) |
| Hardware | NVIDIA-GPU | Jeder Laptop, auch der billigste |
| Tempo | Sekunden/Seite | ~10–30 s/Seite auf schwacher CPU |

Praxisregel: Für sauber gedruckte Unterlagen (Verträge, Rechnungen, Abrechnungen)
reicht der CPU-Weg meistens. Kritische oder komplexe Dokumente (Tabellenwerke,
Handschrift) später auf GPU-Hardware nochmals durchziehen — beide Wege schreiben
dieselbe Output-Struktur, nichts muss umgebaut werden.

Mittelweg (nicht eingerichtet): ein quantisiertes Modell via llama.cpp auf CPU würde
die Modellqualität grob halten, braucht aber 8+ GB RAM, ist sehr langsam (Minuten pro
Seite) und setzt voraus, dass eine GGUF-Konvertierung für diese Modellarchitektur
existiert — derzeit nicht verlässlich gegeben.

## 5. Datenhygiene-Checkliste

- [ ] `outputs/` und `log/` sind gitignored — **niemals** OCR-Ergebnisse oder Server-Logs committen/pushen.
- [ ] Scans und Ergebnisse nur auf verschlüsselten, eigenen Datenträgern ablegen.
- [ ] Keine Cloud-API, keine Web-Demo, kein Upload — auch nicht „nur zum Testen".
- [ ] Beim Transformers-Weg: Modell aus dem lokalen Ordner laden; `trust_remote_code`
  führt den im Modellordner liegenden Code aus — Stand nach dem Download einmal einfrieren/prüfen.
- [ ] Nach Läufen auf fremder/geteilter Hardware: `outputs/`, `log/` und Scans löschen.

## 6. Hardware-Hinweis

- NVIDIA-GPU erforderlich. Der voreingestellte Attention-Backend `fa3`
  (FlashAttention 3) zielt auf Hopper-GPUs (H100/H200); auf älteren Karten
  (Ada/Ampere) beim Serverstart einen anderen `--attention-backend` wählen
  bzw. das vLLM-Image `unlimited-ocr-cu129` als Alternative prüfen.
- `--context-length 32768` und `--mem-fraction-static 0.8` sind die getesteten
  Upstream-Defaults; bei Speicherproblemen zuerst `--concurrency` in `infer.py` senken.
