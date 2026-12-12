# Qwen4-35B-A3B lokálně přes RamaLama na AMD Radeon RX 6700 XT

Note: Jde o AI summarizaci funkcni casti - lze pouzit jako rychly odrazovy mustek, zdroj poznamek.

Ověřený postup, jak lokálně zprovoznit **Qwen4-35B-A3B** (4bit GGUF) přes **RamaLama** a **ROCm**
na grafice se 12 GB VRAM. Zahrnuje stažení modelu, dvě varianty načtení (spojený soubor / původní
díly), spuštění s podporou obrázků (mmproj) i bez ní a napojení na **opencode**.

> Ověřeno v prosinci 2026. Verze obrazů a buildů llama.cpp se rychle mění. Pokud čtete později,
> zkontrolujte, jestli už výchozí image RamaLama podporuje Qwen4 (viz [Proč vlastní image](#proč-vlastní-image)).

---

## Obsah

1. [Testovací sestava](#testovací-sestava)
2. [Jak to funguje (proč se 35B model vejde na 12 GB)](#jak-to-funguje)
3. [Proč GGUF od unsloth a kvantizace UD-Q4_K_XL](#proč-gguf-od-unsloth)
4. [Proč vlastní image a HSA override](#proč-vlastní-image)
5. [Krok 1: Stažení modelu](#krok-1-stažení-modelu)
6. [Krok 2: Příprava image pro RamaLama](#krok-2-příprava-image)
7. [Krok 3: Nahrání modelu do RamaLama](#krok-3-nahrání-modelu-do-ramalama): **varianta A** (spojený soubor) nebo **varianta B** (díly)
8. [Krok 4: Spuštění bez mmproj (jen text)](#krok-4-spuštění-bez-mmproj)
9. [Krok 5: Spuštění s mmproj (text + obrázky)](#krok-5-spuštění-s-mmproj)
10. [Co znamenají hlášky v logu](#co-znamenají-hlášky-v-logu)
11. [Napojení na opencode](#napojení-na-opencode)
12. [Řešení problémů](#řešení-problémů)
13. [Limity a užitečné poznámky](#limity-a-poznámky)
14. [Úklid](#úklid)

---

## Testovací sestava

| | |
|---|---|
| GPU | AMD Radeon RX 6700 XT, 12 GB VRAM (Navi 22, architektura **gfx1031**) |
| RAM | 62 GB (stačí i 32 GB, viz níže) |
| OS | Fedora (kernel 7.x), SELinux zapnutý |
| Kontejnery | podman 5.8 |
| RamaLama | 0.26.0 (výchozí akcelerátor `hip` = ROCm) |
| llama.cpp | upstream image `ghcr.io/ggml-org/llama.cpp:server-rocm-b13186` |
| Disk | zhruba 36 GB na model + 36 GB pro kopii v úložišti RamaLama (+ 36 GB dočasně při spojování) |

---

## Jak to funguje

Qwen4-35B-A3B má 35 miliard parametrů, ale na každý token jich používá jen asi 3 miliardy (odtud „A3B“ = 3B aktivních):

1. **Mixture of Experts (MoE):** každá vrstva má 256 „expertů“, z nichž se na jeden token použije
   jen 8 (+1 sdílený). Experti tvoří většinu velikosti modelu, ale na token se z nich čte jen malá
   část. Proto mohou ležet v **systémové RAM a počítat se na CPU**, zatímco zbytek (attention,
   sdílený expert, embeddingy) běží na **GPU**. llama.cpp to rozdělí **automaticky**: zjistí volnou
   VRAM, na GPU dá vše, co se vejde, a expertní vrstvy podle potřeby přesune do RAM.
2. **N-gram tabulka („engram“, 20B hodnot):** tabulka bigramů a trigramů je jen vyhledávací
   (lookup), nepočítá se s ní. Proto nemusí být ve VRAM. Může zůstat v RAM, nebo ji llama.cpp
   načítá z disku.

Výsledek: 4bit model (asi 36 GB) běží na 12 GB grafice s dostatkem RAM.

---

## Proč GGUF od unsloth

**GGUF** je formát modelů pro llama.cpp, na kterém RamaLama běží. Původní repozitář
`Qwen/Qwen4-35B-A3B` obsahuje safetensors (přes 100 GB) pro vLLM/transformers a pro nás se nehodí.

Zvolili jsme **[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)**, kvantizaci **`UD-Q4_K_XL`**.

**Výhody unsloth:**
- **Dynamic („UD“) kvantizace:** důležité vrstvy mají vyšší přesnost, méně důležité nižší. Při
  stejné velikosti tak model obvykle dosahuje lepší kvality než běžné kvantizace.
- **Velký výběr kvantizací** od 1bitových (asi 21 GB) po 8bitové a BF16. Snadno se vybere podle
  paměti.
- **Rozumné rozdělení souborů:** každá kvantizace má právě **dva soubory**. První obsahuje model,
  druhý jen n-gram tabulku. Ve složce `engram/` je tabulka i v jiných přesnostech (BF16, Q8_0,
  Q5_1, IQ4_NL) a dá se vyměnit bez stahování celého modelu (llama.cpp volba `--ple`).
- **MTP vrstva** (pro spekulativní dekódování) je součástí každé kvantizace.
- **mmproj** (vision část pro obrázky) je ve stejném repozitáři.
- Vychází z **oficiálního** modelu Qwen. Jde o nejstahovanější GGUF verzi s návodem na
  [unsloth.ai/docs/models/qwen4](https://unsloth.ai/docs/models/qwen4).

**Proč `UD-Q4_K_XL`:** 4 bity jsou dobrý kompromis mezi kvalitou a velikostí. Model má 24,7 GB
a n-gram tabulka v IQ4_NL dalších 11,5 GB. Se 12 GB VRAM a 32+ GB RAM to běží pohodlně.

**Alternativy, které jsme nezvolili:**
- `ggml-org/Qwen4-35B-A3B-GGUF` je oficiální konverze llama.cpp. Má jen Q2_K, Q4_K_M a Q8_0
  (Q4 bez imatrix) a je rozdělená do 3 souborů.
- Varianty „Uncensored“, „abliterated“ a „Heretic“ jsou upravené verze od třetích stran.

---

## Proč vlastní image

- RamaLama 0.26.0 (poslední vydání z 4. 11. 2026) má ve výchozím image llama.cpp **bez podpory
  Qwen4**. Ta přibyla v [llama.cpp PR #33626](https://github.com/ggml-org/llama.cpp/pull/33626)
  (sloučeno 3. 12. 2026, první build **b12969**). Proto používáme upstream image llama.cpp.
- Upstream image má vstupní bod nastavený na `/app/llama-server`, kdežto RamaLama spouští
  `llama-server …` sama. Bez úpravy by se program spustil chybně. Proto si postavíme malý
  odvozený image (krok 2).
- Upstream ROCm image je zkompilovaný pro `gfx908;gfx90a;gfx942;gfx1030;gfx1100;gfx1101;gfx1102;gfx1151;gfx1150;gfx1200;gfx1201`.
  **RX 6700 XT (gfx1031) v seznamu chybí** a llama-server bez úpravy spadne (exit kód 139,
  segfault v `libamdhip64.so`). Řešením je proměnná **`HSA_OVERRIDE_GFX_VERSION=10.3.0`**, díky
  které ROCm použije kód pro hardwarově téměř shodnou gfx1030.
  - Výchozí image RamaLama gfx1031 zvládá i bez toho. Proto jiné modely (např. Gemma) běžely bez
    override.
  - Stejně se to týká dalších karet řady RX 6000 mimo gfx1030 (RX 6600/6600 XT/6650 XT = gfx1032 atd.).

---

## Nástroj `gpu_cool.py` ve spouštěcích příkazech

Spouštěcí příkazy níže začínají `python3 "$GPU_COOL" 90 --`. Jde o vlastní pomocný skript, který po
dobu běhu příkazu nastaví **ventilátory grafiky na pevnou hodnotu PWM** (zde 90 %) a po skončení
vrátí automatické řízení. Brání tak přehřívání při dlouhé zátěži. Skript vyžaduje `sudo` (jen pro
ovládání ventilátoru) a hlídá **jen příkaz v popředí**, takže `ramalama serve` **nespouštějte s `-d`**.

Pokud skript nemáte, celý prefix `python3 "$GPU_COOL" 90 --` vynechte. Zbytek příkazu funguje
stejně. Jinak si nastavte cestu:

```bash
export GPU_COOL=/cesta/k/gpu_cool.py
```

---

## Krok 1: Stažení modelu

```bash
mkdir -p ~/models/qwen4
cd ~/models/qwen4
B=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_XL
wget -c "$B/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
wget -c "$B/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"

# volitelně, jen pro práci s obrázky (0,9 GB)
wget -c https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-F16.gguf
```

| část | význam |
|---|---|
| `mkdir -p` | vytvoří složku a nevadí mu, když už existuje |
| `B=…` | zkratka pro společnou část adresy, ať jsou řádky kratší |
| `wget -c` | stáhne soubor. `-c` umožní navázat přerušené stahování: spusťte znovu stejný příkaz |
| `…-00001-of-00002.gguf` | samotný model, 24,7 GB |
| `…-00002-of-00002.gguf` | n-gram tabulka, 11,5 GB. **Je nutná**, bez ní model nenastartuje |
| `mmproj-F16.gguf` | vision část. **F16**, ne BF16, protože karty RDNA2 nemají hardwarovou podporu BF16 |

### Proč ne `ramalama pull` přímo z Hugging Face

- `ramalama pull unsloth/Qwen4-35B-A3B-GGUF` (bez prefixu) hledá na **ollama.com**, protože to je
  výchozí transport RamaLama.
- `ramalama pull hf://unsloth/Qwen4-35B-A3B-GGUF` (bez kvantizace) stáhne jen první díl **BF16**
  (36 GB), a to je nepoužitelné.
- `ramalama pull hf://unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` stáhne jen **první díl** a mmproj.
  N-gram tabulka chybí a model nenastartuje.

Proto stahujeme ručně přes `wget`. Alternativou je nástroj `hf` (Hugging Face CLI, balíček
`huggingface_hub`): `hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir ~/models/qwen4`.

---

## Krok 2: Příprava image

Jednorázově si postavíme odvozený image, se kterým si RamaLama poradí:

```bash
mkdir -p ~/models/llama-image
cd ~/models/llama-image
cat > Containerfile <<'EOF'
FROM ghcr.io/ggml-org/llama.cpp:server-rocm-b13186
ENV PATH=/app:$PATH
ENTRYPOINT []
EOF
podman build -t localhost/llama.cpp-rocm:b13186 .
```

| část | význam |
|---|---|
| `cat > Containerfile <<'EOF' … EOF` | zapíše řádky mezi `EOF` do souboru `Containerfile` |
| `FROM …server-rocm-b13186` | základ: llama-server s ROCm a podporou Qwen4 (build z 11. 12. 2026) |
| `ENV PATH=/app:$PATH` | přidá `/app`, kde leží `llama-server`, do cesty pro hledání programů. RamaLama spouští prostě `llama-server` |
| `ENTRYPOINT []` | zruší původní vstupní bod, aby se `llama-server` nespouštěl dvakrát |
| `podman build -t <jméno> .` | sestaví image z aktuální složky (`.`) a pojmenuje ho |

> Volitelně lze do `Containerfile` přidat i `ENV HSA_OVERRIDE_GFX_VERSION=10.3.0`. Pak není
> potřeba `--env` ve spouštěcím příkazu. Příkazy níže počítají s `--env`.

Novější build najdete mezi tagy `server-rocm-bNNNNN` na
[ghcr.io/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/pkgs/container/llama.cpp).
Pro Qwen4 musí být **b12969 nebo novější**.

---

## Krok 3: Nahrání modelu do RamaLama

RamaLama nespouští model přímo ze složky. U `file://` ho nejdřív **zkopíruje do svého úložiště**
(`~/.local/share/ramalama`) a odtud ho připojí do kontejneru. Kopii je potřeba vytvořit předem
příkazem `ramalama pull`, protože spouštíme s `--pull never` (viz krok 4) a ta volba kopírování
zakazuje.

Vyberte jednu variantu:

### Varianta A: spojení do jednoho souboru

Oba díly spojíme do jednoho GGUF nástrojem `llama-gguf-split` z „full“ image llama.cpp:

```bash
podman run --rm \
  -v ~/models/qwen4:/models:z \
  --entrypoint /app/llama-gguf-split \
  ghcr.io/ggml-org/llama.cpp:full-rocm-b13186 \
  --merge \
  /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  /models/Qwen4-35B-A3B-UD-Q4_K_XL.gguf

ramalama pull file://$HOME/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL.gguf
```

| část | význam |
|---|---|
| `podman run --rm` | spustí kontejner a po skončení ho smaže |
| `-v ~/models/qwen4:/models:z` | zpřístupní složku s modelem uvnitř kontejneru jako `/models`. `:z` povolí přístup přes SELinux |
| `--entrypoint /app/llama-gguf-split` | spustí v image nástroj na dělení a spojování GGUF |
| `…:full-rocm-b13186` | image llama.cpp se všemi nástroji. Pro spojení není potřeba GPU |
| `--merge <první díl> <výstup>` | spojí díly. Stačí zadat první, ostatní si najde sám |
| `ramalama pull file://…` | zkopíruje spojený soubor (36 GB) do úložiště RamaLama |

Cesta k modelu pro další kroky: `file://$HOME/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL.gguf`

### Varianta B: načtení přímo z dílů (bez spojování)

RamaLama umí rozdělený model načíst sama, stačí zadat **první díl**:

```bash
ramalama pull file://$HOME/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

Co se děje:
- Z názvu `…-00001-of-00002.gguf` RamaLama pozná, že jde o model ze 2 dílů. Funguje jen se
  zadaným **prvním** dílem.
- Ve **stejné složce** dohledá `…-00002-of-00002.gguf` a oba díly zkopíruje do úložiště jako
  jeden model.
- Při spuštění předá llama-serveru první díl a llama.cpp si podle metadat (`split.count`)
  načte i ostatní.

Ušetří se krok se spojováním i 36 GB místa navíc. Výsledek je stejný.

Cesta k modelu pro další kroky: `file://$HOME/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`

Kontrola u obou variant: `ramalama list` ukáže nahraný model.

---

## Krok 4: Spuštění bez mmproj

Jen text. Poslední řádek (`file://…`) nastavte podle zvolené varianty z kroku 3:

```bash
python3 "$GPU_COOL" 90 -- \
  ramalama serve \
    --name qwen4 \
    --image localhost/llama.cpp-rocm:b13186 \
    --pull never \
    --env HSA_OVERRIDE_GFX_VERSION=10.3.0 \
    --ctx-size 131072 \
    --temp 1.0 \
    --runtime-args="--load-mode none --top-k 20 --top-p 0.95 --min-p 0.0" \
    file://$HOME/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL.gguf
```

| část | význam |
|---|---|
| `python3 "$GPU_COOL" 90 --` | pevné otáčky ventilátoru GPU na 90 % po dobu běhu (viz [gpu_cool.py](#nástroj-gpu_coolpy-ve-spouštěcích-příkazech)). `--` odděluje volby skriptu od spouštěného příkazu |
| `ramalama serve` | spustí model jako server s webovým rozhraním a API kompatibilním s OpenAI. Běží **v popředí**, výpis je vidět v terminálu |
| `--name qwen4` | jméno kontejneru, pro snadné odkazování (`ramalama stop qwen4`) |
| `--image localhost/llama.cpp-rocm:b13186` | použije image z kroku 2 místo výchozího |
| `--pull never` | nekontroluje novější image na internetu (náš existuje jen lokálně). Proto musí být model nahraný předem (krok 3) |
| `--env HSA_OVERRIDE_GFX_VERSION=10.3.0` | ROCm použije kód pro gfx1030. **Bez toho RX 6700 XT s tímto image spadne** |
| `--ctx-size 131072` | délka kontextu (128k tokenů). Bez ní by se vzalo maximum modelu (1M), a to je zbytečně náročné na paměť |
| `--temp 1.0` | teplota vzorkování podle doporučení Qwen. RamaLama jinak nastavuje 0.8 |
| `--runtime-args="…"` | volby předané přímo llama-serveru: |
| ↳ `--load-mode none` | načte model celý do RAM místo čtení z disku přes mmap. Rychlejší běh, delší start |
| ↳ `--top-k 20` | další token se vybírá jen z 20 nejpravděpodobnějších (doporučení Qwen. Výchozí hodnota llama.cpp je 40) |
| ↳ `--top-p 0.95` | vybírá se z tokenů, které dohromady tvoří 95 % pravděpodobnosti |
| ↳ `--min-p 0.0` | vypne filtr málo pravděpodobných tokenů (doporučení Qwen. Výchozí hodnota llama.cpp je 0.05) |
| `file://…` | model nahraný v kroku 3 |

Rozdělení mezi GPU a CPU se nikde nenastavuje, llama.cpp ho určí samo. Ruční ovládání viz
`--ncmoe` v [řešení problémů](#řešení-problémů).

**Ovládání:**
- **Ctrl+C** zastaví server. `gpu_cool.py` pak vrátí ventilátory na automatiku.
- Připravenost poznáte podle řádku `listening on http://[::]:8080`.
- Webové rozhraní (chat) běží na **http://127.0.0.1:8080**.
- API je na **http://127.0.0.1:8080/v1** (kompatibilní s OpenAI).
- Server poslouchá jen na localhostu (výchozí chování RamaLama).

### Doporučené parametry vzorkování (z karty modelu)

| režim | temperature | top_p | top_k | min_p | presence_penalty | repetition_penalty |
|---|---|---|---|---|---|---|
| **Thinking** (výchozí) | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 |
| Non-thinking | 0.7 | 0.80 | 20 | 0.0 | 1.5 | 1.0 |

Příkaz výše nastavuje thinking režim. Hodnoty jsou jen **výchozí nastavení serveru** a klient
(opencode, webové rozhraní) je může přepsat vlastními. Režim bez přemýšlení se zapíná v dotazu
(`reasoning_effort: "off"`, další úrovně jsou `low`, `high` a `xhigh`).

---

## Krok 5: Spuštění s mmproj

Text i obrázky. Vyžaduje `mmproj-F16.gguf` z kroku 1. U modelů nahraných přes `file://`
ho RamaLama automaticky nepřidá, proto ho připojíme ručně:

```bash
python3 "$GPU_COOL" 90 -- \
  ramalama serve \
    --name qwen4 \
    --image localhost/llama.cpp-rocm:b13186 \
    --pull never \
    --env HSA_OVERRIDE_GFX_VERSION=10.3.0 \
    --engine-args="-v $HOME/models/qwen4/mmproj-F16.gguf:/mnt/mmproj.gguf:ro,z" \
    --ctx-size 131072 \
    --temp 1.0 \
    --runtime-args="--load-mode none --top-k 20 --top-p 0.95 --min-p 0.0 --mmproj /mnt/mmproj.gguf" \
    file://$HOME/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL.gguf
```

Oproti kroku 4 přibyly dvě věci:

| část | význam |
|---|---|
| `--engine-args="-v <soubor>:<cesta v kontejneru>:ro,z"` | připojí soubor mmproj do kontejneru jako `/mnt/mmproj.gguf`. `ro` = jen pro čtení, `z` = povolení přes SELinux. mmproj se čte přímo ze složky, **nemazat ho** |
| `--mmproj /mnt/mmproj.gguf` (v `--runtime-args`) | řekne llama-serveru, ať vision část načte |

Úspěch poznáte v logu podle `loaded multimodal model, '/mnt/mmproj.gguf'`. Ve webovém rozhraní
pak jde k dotazu přiložit obrázek.

**Co tím získáte:** popis a analýzu fotek, čtení textu ze screenshotů a skenů (OCR), čtení grafů
a tabulek, převod screenshotu webu nebo aplikace na kód a ladění podle screenshotu chyby.
**Generovat obrázky model neumí.** Odpovídá vždy textem, nanejvýš napíše SVG kód.

**Cena:** asi 1 GB VRAM navíc (llama.cpp přesune trochu víc expertů do RAM) a každý obrázek
zabere v kontextu stovky až tisíce tokenů.

**Volitelné ladění** (přidat na konec `--runtime-args`):
- `--image-max-tokens 4096` zvýší limit tokenů na obrázek (výchozí 2116). Pomůže u hustého
  drobného textu, stojí víc paměti a kontextu.
- `--image-min-tokens 1024` je pro „grounding“, tedy určování polohy objektů v souřadnicích.
- `--no-mmproj-offload` nechá vision část na CPU, když dochází VRAM.

---

## Co znamenají hlášky v logu

Všechno níže jsou **varování, ne chyby**. Model s nimi běží normálně.

| hláška | význam |
|---|---|
| `LLAMA_ARG_HOST / LLAMA_ARG_PORT … will be overwritten` | upstream image má výchozí adresu a port v proměnných, RamaLama je přepíše. Neškodné |
| `tensor overrides to CPU are used with mmap enabled` | llama.cpp poslalo experty do RAM. Navrhuje `--load-mode none`, a to už v příkazu máme |
| `model has unused tensor blk.40.*` (desítky řádků) | vrstva 40 je **MTP** (`nextn`) pro spekulativní dekódování, které není zapnuté. Přeskočí se |
| `Flash Attention … not supported, set to disabled` | ROCm backend zatím neumí flash attention pro nový typ attention v Qwen4. Funguje to, jen o něco pomaleji |
| `n_threads = 8` | výpočty na CPU v 8 vláknech (nastavuje RamaLama) |
| `Qwen-VL models require at minimum 1024 image tokens … grounding` | viz `--image-min-tokens` výše |
| `image max tokens is capped to 2116` | viz `--image-max-tokens` výše |
| `n_slots = 4, n_ctx_slot = 131072, kv_unified = 'true'` | až 4 souběžné dotazy sdílejí jeden kontext 128k. Jeden dotaz může využít celý |
| `chat template supports preserving reasoning` | model si v konverzaci drží předchozí úvahy (výchozí u Qwen4). Dlouhé konverzace tak rychleji plní kontext |

---

## Napojení na opencode

`ramalama serve` už poskytuje API kompatibilní s OpenAI, žádný další příkaz není potřeba. Do
`~/.config/opencode/opencode.json` stačí do sekce `"providers"` přidat:

```json
"ramalama-qwen4": {
  "name": "RamaLama — Qwen4 (serve)",
  "package": "@opencode/ai/providers/openai-compatible",
  "settings": {
    "baseURL": "http://127.0.0.1:8080/v1"
  },
  "models": {
    "qwen4-35b-a3b": {
      "modelID": "/home/<uzivatel>/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL.gguf",
      "name": "Qwen4 35B-A3B (local)",
      "capabilities": {
        "tools": true,
        "input": ["text", "image"],
        "output": ["text"]
      },
      "limit": {
        "context": 131072,
        "output": 32768
      }
    }
  }
}
```

| klíč | význam |
|---|---|
| `package` | obecný provider pro API kompatibilní s OpenAI |
| `baseURL` | adresa serveru z kroku 4/5 |
| `modelID` | **název, pod kterým server model hlásí**. RamaLama ho nastavuje na plnou cestu k souboru na hostiteli. U varianty B končí `-00001-of-00002.gguf`. Přesnou hodnotu zjistíte příkazem níže |
| `tools: true` | model umí volat nástroje (čtení souborů, příkazy…). Ověřeno, funguje |
| `input: ["text", "image"]` | `"image"` jen při spuštění s mmproj (krok 5) |
| `context` | musí odpovídat `--ctx-size` |
| `output` | rezerva pro odpověď. Více = delší odpovědi, ale opencode dřív zkracuje historii |

Zjištění správného `modelID` (server musí běžet):

```bash
curl -s http://127.0.0.1:8080/v1/models | python3 -m json.tool | grep '"id"'
```

Po úpravě restartujte opencode a vyberte model „Qwen4 35B-A3B (local)“. Server musí přitom běžet.

---

## Řešení problémů

| příznak | příčina a řešení |
|---|---|
| `ramalama serve` skončí s **exit kódem 139**, v `journalctl -k` je `general protection fault … libamdhip64.so` | chybí `--env HSA_OVERRIDE_GFX_VERSION=10.3.0` (gfx1031 není v upstream image) |
| `Error: file://… does not exist`, přestože soubor existuje | model není v úložišti RamaLama a `--pull never` zakazuje ho tam zkopírovat. Spusťte nejdřív `ramalama pull file://…` (krok 3) |
| `unknown model architecture: 'qwen4_moe'` | běží starý llama.cpp. Zkontrolujte `--image`, build musí být ≥ b12969 |
| nedostatek paměti GPU (`out of memory`) | přidejte `--ncmoe 30` (experti z 30 vrstev do RAM, model má 40 vrstev). Případně zmenšete `--ctx-size` |
| ventilátory se hned vrátí na automatiku | `ramalama serve` běží na pozadí. Nespouštějte s `-d` |
| `/mnt/mmproj.gguf` nenalezen | zkontrolujte cestu v `--engine-args`. Cesta v `-v` a v `--mmproj` musí sedět |
| `Permission denied` u připojeného souboru | v `-v …` chybí `,z` (SELinux) |
| `/app/llama-gguf-split` neexistuje | vypište obsah image: `podman run --rm --entrypoint ls ghcr.io/ggml-org/llama.cpp:full-rocm-b13186 /app` |

Užitečné příkazy:
- `ramalama list` vypíše modely v úložišti.
- `ramalama ps` ukáže běžící servery.
- `ramalama stop qwen4` zastaví server.
- `coredumpctl list` vypíše pády procesů.
- `journalctl -k --since "-1h" | grep -i fault` ukáže chyby z kernelu.

---

## Limity a poznámky

- **Velikost kontextu:** 1 token odpovídá zhruba 3–4 znakům anglického textu nebo kódu (čeština
  potřebuje víc). 128k tokenů je asi **400–500 KB textu**, maximum modelu (1M tokenů) asi 3–4 MB.
  Velké soubory (desítky MB) se celé nevejdou. Pracujte s nimi po částech (hledání přes `grep`,
  čtení vybraných řádků, předfiltrování logů).
- **Delší kontext:** Qwen4 má paměť kontextu jen v 10 ze 40 vrstev, takže je relativně levná
  (odhadem asi 2,5 GB na 128k, asi 6 GB na 262k tokenů). Více kontextu ale ubere VRAM a llama.cpp
  přesune víc expertů do RAM, takže model zpomalí.
- **Doporučení Qwen pro délku výstupu** (262k pro uvažování, 131k pro odpověď) předpokládá
  kontext 1M. Při 128k jsou prakticky omezené velikostí kontextu.
- **Nastavení pro video** z karty modelu platí jen pro vLLM a SGLang. Pro llama.cpp nejsou relevantní.
- **Možné zrychlení do budoucna:** MTP (spekulativní dekódování). RamaLama má volby
  `--spec-type` a `--model-draft`. Podporu pro Qwen4 jsme zatím neověřovali.

---

## Úklid

Po `ramalama pull` má RamaLama vlastní kopii modelu, takže soubory ve `~/models/qwen4` nejsou
k běhu potřeba. **Výjimkou je `mmproj-F16.gguf`**, který se připojuje přímo odtamtud.

```bash
ramalama list                              # zobrazí modely v úložišti
ramalama rm <NAME z ramalama list>         # smaže nepotřebnou kopii (např. variantu, kterou nepoužíváte)
rm ~/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_XL*.gguf   # smaže stažené díly a spojený soubor; mmproj zůstane
```
