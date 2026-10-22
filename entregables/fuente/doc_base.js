// Piezas de formato del documento tecnico (estilos, tablas, figuras, ecuaciones).
const fs = require("fs");
const {
  Paragraph, TextRun, Table, TableRow, TableCell, WidthType, AlignmentType, BorderStyle,
  ShadingType, HeadingLevel, ImageRun, LevelFormat, Footer, PageNumber, TableLayoutType,
} = require("docx");

const FUENTE = "Calibri";
const ROJO = "A6192E";        // acento Diablos Rojos
const GRIS = "595959";
const ANCHO = 9360;           // ancho util en DXA (carta, margenes de 1 in)

const estilos = {
  default: { document: { run: { font: FUENTE, size: 21 }, paragraph: { spacing: { after: 100, line: 264 } } } },
  paragraphStyles: [
    { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { size: 28, bold: true, color: ROJO, font: FUENTE },
      paragraph: { spacing: { before: 260, after: 100 }, outlineLevel: 0, keepNext: true } },
    { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { size: 23, bold: true, color: "262626", font: FUENTE },
      paragraph: { spacing: { before: 180, after: 70 }, outlineLevel: 1, keepNext: true } },
    { id: "Pie", name: "Pie de tabla", basedOn: "Normal", run: { size: 17, italics: true, color: GRIS },
      paragraph: { spacing: { before: 40, after: 160 } } },
  ],
};

const numeracion = {
  config: [
    { reference: "vinetas", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] },
    { reference: "numeros", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 360, hanging: 300 } } } }] },
  ],
};

// texto con **negritas** y *cursivas* simples
function runs(texto, extra = {}) {
  const partes = texto.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g).filter(Boolean);
  return partes.map((p) => {
    if (p.startsWith("**")) return new TextRun({ text: p.slice(2, -2), bold: true, ...extra });
    if (p.startsWith("*")) return new TextRun({ text: p.slice(1, -1), italics: true, ...extra });
    return new TextRun({ text: p, ...extra });
  });
}

const P = (texto, op = {}) => new Paragraph({ children: runs(texto), alignment: AlignmentType.JUSTIFIED, ...op });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const V = (t) => new Paragraph({ numbering: { reference: "vinetas", level: 0 }, children: runs(t), spacing: { after: 60 } });
const N = (t) => new Paragraph({ numbering: { reference: "numeros", level: 0 }, children: runs(t), spacing: { after: 60 } });
const PIE = (t) => new Paragraph({ style: "Pie", children: runs(t) });

// ecuacion en linea propia, centrada, en Cambria Math
const EC = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 120 },
  children: [new TextRun({ text: t, font: "Cambria Math", size: 22 })] });

const borde = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const bordes = { top: borde, bottom: borde, left: borde, right: borde };

// tabla: encabezados, filas (arrays de strings), anchos relativos; numeros alineados a la derecha
function TABLA(enc, filas, rel, op = {}) {
  const total = rel.reduce((a, b) => a + b, 0);
  const anchos = rel.map((x) => Math.round((x / total) * ANCHO));
  anchos[anchos.length - 1] += ANCHO - anchos.reduce((a, b) => a + b, 0);
  const celda = (txt, i, cabeza, resaltar) => new TableCell({
    width: { size: anchos[i], type: WidthType.DXA }, borders: bordes,
    shading: cabeza ? { fill: ROJO, type: ShadingType.CLEAR, color: "auto" }
      : resaltar ? { fill: "F7E8EA", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ spacing: { after: 0, line: 240 },
      alignment: i > 0 && !cabeza && /^[-+−]?[\d.,%]+/.test(txt) && (op.numDesde ?? 1) <= i ? AlignmentType.RIGHT
        : (cabeza && i >= (op.numDesde ?? 1) ? AlignmentType.CENTER : AlignmentType.LEFT),
      children: runs(String(txt), { size: 18, bold: cabeza || undefined, color: cabeza ? "FFFFFF" : undefined }) })],
  });
  return new Table({
    width: { size: ANCHO, type: WidthType.DXA }, columnWidths: anchos, layout: TableLayoutType.FIXED,
    rows: [new TableRow({ tableHeader: true, children: enc.map((t, i) => celda(t, i, true)) }),
      ...filas.map((f, k) => new TableRow({ cantSplit: true,
        children: f.map((t, i) => celda(t, i, false, (op.resaltar || []).includes(k))) }))],
  });
}

// figura PNG escalada al ancho pedido (en pulgadas), conservando proporcion
function FIG(ruta, anchoIn) {
  const buf = fs.readFileSync(ruta);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const px = anchoIn * 96;
  return new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 80, after: 40 },
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: px, height: Math.round((px * h) / w) },
      altText: { title: "figura", description: ruta.split(/[\\/]/).pop(), name: "fig" } })] });
}

const pie = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: "Stuff+ LMB · Hackathon ISAC–Diablos Rojos 2026 · ", size: 16, color: GRIS }),
    new TextRun({ children: [PageNumber.CURRENT], size: 16, color: GRIS })] })] });

// formato de numeros en espanol de Mexico: punto decimal, coma de miles, signo menos tipografico
const f = (x, d = 2, signo = false) => {
  if (x === null || x === undefined) return "—";
  const s = Math.abs(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  return (x < 0 ? "−" : signo && x > 0 ? "+" : "") + s;
};
const ent = (x) => Number(x).toLocaleString("en-US");

module.exports = { estilos, numeracion, P, H1, H2, V, N, PIE, EC, TABLA, FIG, pie, f, ent, runs, ROJO, GRIS, ANCHO, FUENTE };
