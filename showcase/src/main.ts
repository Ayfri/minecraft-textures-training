interface Generated {
  item: string[];
  block: string[];
  unknown: string[];
  ms: number;
}

type Kind = "item" | "block";

const KINDS: Kind[] = ["item", "block"];
const VARIANTS = 4;
/** Une génération coûte ~55 ms de bout en bout : 200 ms d'attente suffisent à ne pas lancer une requête par lettre en tapant vite. */
const DEBOUNCE_MS = 200;
const EXAMPLES = [
  "emerald_sword", "frosted_mythril_sword", "brass_bricks", "chiseled_jacaranda_bookshelf", "copper_apple",
  "amethyst_planks", "crystal_sculk_ore", "golden_tomato", "pink_cherry_blossom_glass", "oxidized_cut_zinc_tiles",
];

function element<T extends HTMLElement>(selector: string): T {
  const found = document.querySelector<T>(selector);
  if (!found) throw new Error(`élément ${selector} absent de index.html`);
  return found;
}

const nameInput = element<HTMLInputElement>("#name");
const guidanceInput = element<HTMLInputElement>("#guidance");
const guidanceValue = element<HTMLOutputElement>("#guidance-value");
const status = element<HTMLSpanElement>("#status");
const unknown = element<HTMLParagraphElement>("#unknown");

const COPY_SIZE = 512;

/** Agrandit la texture 16x16 sans lissage (pixels nets) et la met dans le presse-papiers en PNG. */
async function copyUpscaled(image: HTMLImageElement): Promise<void> {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = COPY_SIZE;
  const context = canvas.getContext("2d");
  if (!context) throw new Error("canvas 2D indisponible");
  context.imageSmoothingEnabled = false;
  context.drawImage(image, 0, 0, COPY_SIZE, COPY_SIZE);
  const blob = new Promise<Blob>((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("encodage PNG impossible"))), "image/png"));
  await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
}

function copyButton(image: HTMLImageElement): HTMLButtonElement {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "copy";
  button.textContent = "Copier";
  button.addEventListener("click", async () => {
    try {
      await copyUpscaled(image);
      button.textContent = "Copié !";
    } catch {
      button.textContent = "Échec";
    }
    setTimeout(() => (button.textContent = "Copier"), 1200);
  });
  return button;
}

/** Les tuiles sont créées une fois, chaque réponse ne change que leur image : pas de clignotement pendant la frappe. */
const tiles = Object.fromEntries(KINDS.map((kind) => {
  const row = element<HTMLDivElement>(`#${kind}`);
  return [kind, Array.from({ length: VARIANTS }, () => {
    const tile = document.createElement("div");
    tile.className = "tile";
    const link = document.createElement("a");
    const image = document.createElement("img");
    image.alt = "";
    link.append(image);
    tile.append(link, copyButton(image));
    row.append(tile);
    return { link, image };
  })];
})) as Record<Kind, { link: HTMLAnchorElement; image: HTMLImageElement }[]>;

let seed = 0;
let timer: ReturnType<typeof setTimeout> | undefined;
let inFlight: AbortController | undefined;

function schedule(): void {
  clearTimeout(timer);
  timer = setTimeout(generate, DEBOUNCE_MS);
}

async function generate(): Promise<void> {
  /** Une réponse plus ancienne que la frappe en cours ne doit jamais écraser la plus récente. */
  inFlight?.abort();
  const controller = new AbortController();
  inFlight = controller;
  const name = nameInput.value.trim();
  history.replaceState(null, "", name ? `#${encodeURIComponent(name)}` : location.pathname);
  const params = new URLSearchParams({ name, seed: String(seed), guidance: guidanceInput.value });
  const start = performance.now();
  try {
    const response = await fetch(`/api/generate?${params}`, { signal: controller.signal });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    render((await response.json()) as Generated, name, performance.now() - start);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") return;
    status.textContent = "API injoignable : lance uv run serve.py";
    status.classList.add("error");
  }
}

function render(generated: Generated, name: string, totalMs: number): void {
  const file = name.replace(/[\s]+/g, "_") || "unconditional";
  for (const kind of KINDS) {
    generated[kind].forEach((src, index) => {
      const tile = tiles[kind][index];
      if (!tile) return;
      tile.image.src = src;
      tile.link.href = src;
      tile.link.download = `${kind}_${file}_${index}.png`;
    });
  }
  unknown.hidden = generated.unknown.length === 0;
  unknown.textContent = `Mots jamais vus, devinés par leur sens : ${generated.unknown.join(", ")}`;
  status.classList.remove("error");
  status.textContent = `${generated.ms.toFixed(0)} ms sur le GPU, ${totalMs.toFixed(0)} ms en tout`;
}

nameInput.addEventListener("input", schedule);
guidanceInput.addEventListener("input", () => {
  guidanceValue.value = guidanceInput.value;
  schedule();
});
element<HTMLButtonElement>("#reroll").addEventListener("click", () => {
  seed += 1;
  void generate();
});

const examples = element<HTMLDivElement>("#examples");
for (const example of EXAMPLES) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = example;
  button.addEventListener("click", () => {
    nameInput.value = example;
    void generate();
  });
  examples.append(button);
}

nameInput.value = decodeURIComponent(location.hash.slice(1)) || "emerald_sword";
void generate();
