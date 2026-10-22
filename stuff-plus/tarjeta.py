# Tarjeta de beisbol del pitcher: frente (Stuff+ y mapa de movimiento) y reverso (arsenal,
# Stuff+ por pitch y lectura de scout). Arma un HTML autocontenido que el dashboard muestra
# con st.components.v1.html; el boton "Descargar" lo guarda como PNG.
# Diseño propio inspirado en el formato de las tarjetas (no reproduce el de ninguna marca).
import json
import re
from html import escape

NOMBRE_PITCH = {"FF": "recta", "SI": "sinker", "CT": "cutter", "SL": "slider", "CU": "curva",
                "CH": "cambio", "FS": "splitter"}

# nivel por percentil del Stuff+ en Harp Helu entre pitcher-temporadas de la liga
NIVELES = [  # (percentil minimo, etiqueta, color de marco, color de texto sobre el marco)
    (97, "ÉLITE · TOP 3%", "#C9A227", "#16110F"),
    (85, "MUY BUENO · TOP 15%", "#8E99A4", "#16110F"),
    (40, "PROMEDIO", "#B3121E", "#FBFAF7"),
    (0, "BAJO EL PROMEDIO", "#4A4340", "#FBFAF7"),
]

# area del mapa de movimiento (px dentro del svg) y rango en pulgadas
MX0, MX1, MY0, MY1, RANGO = 30, 426, 20, 270, 25.0


def nivel(percentil):
    for minimo, etiqueta, marco, texto in NIVELES:
        if percentil >= minimo:
            return etiqueta, marco, texto
    return NIVELES[-1][1:]


def _px(hb, ivb):
    x = MX0 + (max(-RANGO, min(RANGO, hb)) + RANGO) / (2 * RANGO) * (MX1 - MX0)
    y = MY0 + (RANGO - max(-RANGO, min(RANGO, ivb))) / (2 * RANGO) * (MY1 - MY0)
    return x, y


def lectura_scout(pitches, costo, costo_liga):
    # Texto corto a partir de los numeros: mejor pitch en CDMX, el que mas sufre y una sugerencia.
    if not pitches:
        return ""
    mejor = max(pitches, key=lambda p: p["stuff_hh"])
    rel = lambda p: p["stuff_hh"] - p["stuff_mar"]
    sufre = min(pitches, key=rel)
    n = lambda p: NOMBRE_PITCH.get(p["abrev"], p["abrev"])
    el = lambda p: "la" if p["abrev"] == "CU" else "el"          # "la curva", "el slider"...
    t = f"Su mejor arma en CDMX es {el(mejor)} {n(mejor)} (Stuff+ {mejor['stuff_hh']:.0f})"
    t += f", que aguanta la altitud mejor que el promedio ({rel(mejor):+.0f}). " if rel(mejor) >= 1 else ". "
    if rel(sufre) <= -1 and sufre is not mejor:
        t += (f"{el(sufre).capitalize()} {n(sufre)} es {'la' if el(sufre) == 'la' else 'el'} que más sufre en el aire "
              f"delgado ({rel(sufre):+.0f} frente al promedio). ")
        t += f"Para Harp Helú: más {n(mejor)}, menos {n(sufre)}."
    else:
        t += "Su arsenal conserva su valor relativo en altitud."
    comp = "menos" if costo < costo_liga else "más"
    t += f" En total, CDMX le cuesta {costo:+.1f} carreras por 100 pitches, {comp} que al pitcher promedio ({costo_liga:+.1f})."
    return t


def html_tarjeta(d):
    """d: nombre, linea (mano y arsenal), temporada, n_pitches, stuff_hh, stuff_mar, costo, percentil,
    scout, y pitches: lista de dicts con abrev, velo, ivb, hb, uso, stuff_hh, stuff_mar, whiff, gb, hard,
    ivb_mar, hb_mar, ivb_hh, hb_hh (HB del lado del brazo)."""
    etiqueta, marco, texto_marco = nivel(d["percentil"])
    P = d["pitches"]

    # --- mapa de movimiento: circulo vacio = nivel del mar, relleno = Harp Helu, flecha entre ambos
    puntos, etiquetas = [], []
    for p in P:
        x0, y0 = _px(p["hb_mar"], p["ivb_mar"])
        x1, y1 = _px(p["hb_hh"], p["ivb_hh"])
        dx, dy = x1 - x0, y1 - y0
        dist = (dx * dx + dy * dy) ** 0.5
        flecha = ""
        if dist > 18:   # recorta la flecha para que no tape los circulos
            k0, k1 = 9 / dist, (dist - 10) / dist
            flecha = (f'<line x1="{x0 + dx * k0:.1f}" y1="{y0 + dy * k0:.1f}" x2="{x0 + dx * k1:.1f}" y2="{y0 + dy * k1:.1f}" '
                      f'stroke="#F2504B" stroke-width="1.6" marker-end="url(#flecha)"></line>')
        lx, ly = x0 + 12, y0 - 8
        while any(abs(lx - ex) < 34 and abs(ly - ey) < 15 for ex, ey in etiquetas):
            ly += 15
        etiquetas.append((lx, ly))
        puntos.append(
            f'{flecha}<circle cx="{x0:.1f}" cy="{y0:.1f}" r="8" fill="none" stroke="#D9D3CE" stroke-width="2"></circle>'
            f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="8" fill="#F2504B"></circle>'
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#FBFAF7" font-size="13" font-weight="700" '
            f'font-family="Barlow Condensed, sans-serif">{escape(p["abrev"])}</text>')
    xc, yc = _px(0, 0)
    xm10, _ = _px(-10, 0); xp10, _ = _px(10, 0); _, y15 = _px(0, 15); _, ym10 = _px(0, -10)
    desc_mapa = "; ".join(f"{NOMBRE_PITCH.get(p['abrev'], p['abrev'])}: IVB {p['ivb_mar']:.0f} a {p['ivb_hh']:.0f}, "
                          f"HB {p['hb_mar']:.0f} a {p['hb_hh']:.0f}" for p in P)

    # --- tabla del reverso
    fila = lambda p, bg: "".join(
        f'<div style="background:{bg};padding:6px 4px;{al}">{v}</div>' for v, al in [
            (escape(p["abrev"]), "font-weight:600"), (f'{p["velo"]:.1f}', "text-align:right"),
            (f'{p["ivb"]:.1f}', "text-align:right"), (f'{p["hb"]:.1f}', "text-align:right"),
            (f'{100 * p["uso"]:.0f}%', "text-align:right"), (f'{p["stuff_hh"]:.0f}', "text-align:right;font-weight:700"),
            (f'{100 * p["whiff"]:.0f}%', "text-align:right"), (f'{100 * p["gb"]:.0f}%', "text-align:right"),
            (f'{100 * p["hard"]:.0f}%', "text-align:right")])
    filas = "".join(fila(p, "#FBFAF7" if i % 2 == 0 else "#ECE6DE") for i, p in enumerate(P))
    enc = "".join(f'<div style="background:{"#B3121E" if h == "ST+ CDMX" else "#16110F"};color:#FBFAF7;'
                  f'font-family:Barlow Condensed,sans-serif;font-weight:700;padding:6px 4px;'
                  f'{"" if h == "PITCH" else "text-align:right"}">{h}</div>'
                  for h in ["PITCH", "MPH", "IVB", "HB", "USO", "ST+ CDMX", "WHIFF", "ROLL.", "DURO"])

    # --- barras de Stuff+ por pitch (escala 60-140, 100 = promedio del parque)
    ancho = lambda v: max(4, min(1, (v - 60) / 80) * 330)
    alto_fila = 26
    barras = []
    for i, p in enumerate(P):
        y = 6 + i * alto_fila
        d_rel = p["stuff_hh"] - p["stuff_mar"]
        barras.append(
            f'<text x="0" y="{y + 15}" fill="#16110F" font-size="13" font-weight="700" font-family="Barlow Condensed, sans-serif">{escape(p["abrev"])}</text>'
            f'<rect x="30" y="{y}" width="{ancho(p["stuff_mar"]):.0f}" height="9" rx="2" fill="#8C847F"></rect>'
            f'<rect x="30" y="{y + 10}" width="{ancho(p["stuff_hh"]):.0f}" height="9" rx="2" fill="#B3121E"></rect>'
            f'<text x="{36 + ancho(max(p["stuff_hh"], p["stuff_mar"])):.0f}" y="{y + 17}" fill="#16110F" font-size="12" '
            f'font-weight="600" font-family="Barlow, sans-serif">{p["stuff_hh"]:.0f} ({d_rel:+.0f})</text>')
    alto_barras = 6 + len(P) * alto_fila + 16
    x100 = 30 + ancho(100)
    desc_barras = "; ".join(f"{NOMBRE_PITCH.get(p['abrev'], p['abrev'])} {p['stuff_mar']:.0f} a nivel del mar y "
                            f"{p['stuff_hh']:.0f} en CDMX" for p in P)

    fuente = ('<link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800'
              '&family=Barlow:wght@400;500;600&display=swap" rel="stylesheet">')
    return f"""<!doctype html><html lang="es"><head><meta charset="utf-8">{fuente}
<script src="https://cdnjs.cloudflare.com/ajax/libs/html2canvas/1.4.1/html2canvas.min.js"></script>
<style>
body{{margin:0;font-family:Barlow,sans-serif;color:#16110F;background:transparent}}
.carta{{width:500px;height:700px;box-sizing:border-box;padding:14px;border-radius:22px}}
.interior{{width:100%;height:100%;box-sizing:border-box;border-radius:12px;padding:16px;display:flex;flex-direction:column;gap:12px;overflow:hidden}}
.cond{{font-family:'Barlow Condensed',sans-serif}}
.oculta{{display:none}}
.gira{{animation:gira .35s ease}}
@keyframes gira{{0%{{transform:scaleX(1)}}50%{{transform:scaleX(0)}}100%{{transform:scaleX(1)}}}}
.botones{{display:flex;gap:8px;margin:10px 0 0;width:500px}}
.botones button{{flex:1;min-height:44px;border:0;border-radius:8px;font:600 15px Barlow,sans-serif;cursor:pointer}}
@media (prefers-reduced-motion: reduce){{.gira{{animation:none}}}}
</style></head><body>
<div id="caja">
<div id="frente" class="carta" style="background:{marco}">
 <div class="interior" style="background:#FBFAF7;gap:14px">
  <div style="display:flex;justify-content:space-between;align-items:flex-start">
   <div style="display:flex;flex-direction:column;gap:6px">
    <div class="cond" style="align-self:flex-start;background:{marco};color:{texto_marco};font-weight:800;font-size:16px;letter-spacing:.12em;padding:5px 12px;border-radius:4px">{etiqueta}</div>
    <div class="cond" style="font-weight:600;font-size:14px;letter-spacing:.1em;color:#5A5350">{escape(d["temporada"])}</div>
   </div>
   <div style="width:104px;height:104px;border-radius:52px;background:#16110F;color:#FBFAF7;display:flex;flex-direction:column;align-items:center;justify-content:center;border:4px solid {marco};box-sizing:border-box">
    <div class="cond" style="font-weight:800;font-size:48px;line-height:1">{d["stuff_hh"]:.0f}</div>
    <div class="cond" style="font-weight:600;font-size:11px;letter-spacing:.08em;line-height:1.1;text-align:center">STUFF+<br>CDMX</div>
   </div>
  </div>
  <div style="background:#16110F;border-radius:10px;padding:12px 12px 8px;display:flex;flex-direction:column;gap:6px">
   <div style="display:flex;justify-content:space-between;align-items:center;color:#FBFAF7">
    <div class="cond" style="font-weight:700;font-size:15px;letter-spacing:.1em">MAPA DE MOVIMIENTO</div>
    <div style="display:flex;gap:12px;font-size:12px;color:#D9D3CE">
     <div style="display:flex;align-items:center;gap:5px"><svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4.5" fill="none" stroke="#D9D3CE" stroke-width="1.5"></circle></svg>Nivel del mar</div>
     <div style="display:flex;align-items:center;gap:5px"><svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="5" fill="#F2504B"></circle></svg>Harp Helú</div>
    </div>
   </div>
   <svg width="444" height="290" viewBox="0 0 456 290" role="img" aria-label="Mapa de movimiento. {escape(desc_mapa)}">
    <defs><marker id="flecha" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#F2504B"></path></marker></defs>
    <rect x="{MX0}" y="{MY0}" width="{MX1 - MX0}" height="{MY1 - MY0}" fill="#211A17"></rect>
    <line x1="{xm10:.1f}" y1="{MY0}" x2="{xm10:.1f}" y2="{MY1}" stroke="#2E2522"></line>
    <line x1="{xp10:.1f}" y1="{MY0}" x2="{xp10:.1f}" y2="{MY1}" stroke="#2E2522"></line>
    <line x1="{MX0}" y1="{y15:.1f}" x2="{MX1}" y2="{y15:.1f}" stroke="#2E2522"></line>
    <line x1="{MX0}" y1="{ym10:.1f}" x2="{MX1}" y2="{ym10:.1f}" stroke="#2E2522"></line>
    <line x1="{xc:.1f}" y1="{MY0}" x2="{xc:.1f}" y2="{MY1}" stroke="#4A403C"></line>
    <line x1="{MX0}" y1="{yc:.1f}" x2="{MX1}" y2="{yc:.1f}" stroke="#4A403C"></line>
    <text x="{xc:.1f}" y="286" fill="#B5ADA8" font-size="11" text-anchor="middle" font-family="Barlow, sans-serif">HB lado del brazo (in) →</text>
    <text x="14" y="145" fill="#B5ADA8" font-size="11" text-anchor="middle" font-family="Barlow, sans-serif" transform="rotate(-90 14 145)">IVB (in)</text>
    <text x="{xm10:.1f}" y="282" fill="#8C847F" font-size="10" text-anchor="middle" font-family="Barlow, sans-serif">-10</text>
    <text x="{xp10:.1f}" y="282" fill="#8C847F" font-size="10" text-anchor="middle" font-family="Barlow, sans-serif">+10</text>
    <text x="26" y="{y15 + 4:.1f}" fill="#8C847F" font-size="10" text-anchor="end" font-family="Barlow, sans-serif">15</text>
    <text x="26" y="{ym10 + 4:.1f}" fill="#8C847F" font-size="10" text-anchor="end" font-family="Barlow, sans-serif">-10</text>
    {"".join(puntos)}
   </svg>
  </div>
  <div style="background:#B3121E;color:#FBFAF7;border-radius:8px;padding:10px 14px;display:flex;flex-direction:column;gap:2px">
   <div class="cond" style="font-weight:800;font-size:32px;line-height:1.05;letter-spacing:.02em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{escape(d["nombre"].upper())}</div>
   <div class="cond" style="font-weight:600;font-size:16px;letter-spacing:.08em">{escape(d["linea"].upper())}</div>
  </div>
  <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px">
   <div style="border:1.5px solid #D9D3CE;border-radius:8px;padding:8px 10px"><div style="font-size:12px;color:#5A5350;font-weight:600">Nivel del mar</div><div class="cond" style="font-weight:800;font-size:26px;line-height:1">{d["stuff_mar"]:.0f}</div></div>
   <div style="border:1.5px solid #D9D3CE;border-radius:8px;padding:8px 10px"><div style="font-size:12px;color:#5A5350;font-weight:600">Costo en CDMX</div><div class="cond" style="font-weight:800;font-size:26px;line-height:1">{d["costo"]:+.1f} <span style="font-size:13px;font-weight:600">C/100</span></div></div>
   <div style="border:1.5px solid #D9D3CE;border-radius:8px;padding:8px 10px"><div style="font-size:12px;color:#5A5350;font-weight:600">Percentil liga</div><div class="cond" style="font-weight:800;font-size:26px;line-height:1">{d["percentil"]:.0f}</div></div>
  </div>
 </div>
</div>
<div id="reverso" class="carta oculta" style="background:#16110F">
 <div class="interior" style="background:#F3EFE9">
  <div style="display:flex;justify-content:space-between;align-items:flex-end;border-bottom:3px solid #B3121E;padding-bottom:8px">
   <div style="display:flex;flex-direction:column;gap:2px;min-width:0">
    <div class="cond" style="font-weight:800;font-size:28px;line-height:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{escape(d["nombre"].upper())}</div>
    <div style="font-size:13px;color:#5A5350;font-weight:500">{escape(d["detalle"])}</div>
   </div>
   <div class="cond" style="font-weight:700;font-size:14px;letter-spacing:.1em;color:#B3121E">ARSENAL</div>
  </div>
  <div style="display:grid;grid-template-columns:46px repeat(8,minmax(0,1fr));font-size:13px;border-radius:6px;overflow:hidden">{enc}{filas}</div>
  <div style="display:flex;flex-direction:column;gap:6px">
   <div style="display:flex;justify-content:space-between;align-items:center">
    <div class="cond" style="font-weight:700;font-size:15px;letter-spacing:.08em">STUFF+ POR PITCH: MAR VS CDMX</div>
    <div style="display:flex;gap:10px;font-size:12px;color:#5A5350">
     <div style="display:flex;align-items:center;gap:4px"><svg width="12" height="12" aria-hidden="true"><rect width="12" height="12" rx="2" fill="#8C847F"></rect></svg>Mar</div>
     <div style="display:flex;align-items:center;gap:4px"><svg width="12" height="12" aria-hidden="true"><rect width="12" height="12" rx="2" fill="#B3121E"></rect></svg>CDMX</div>
    </div>
   </div>
   <svg width="436" height="{alto_barras}" viewBox="0 0 436 {alto_barras}" role="img" aria-label="Stuff+ por pitch. {escape(desc_barras)}">
    <line x1="{x100:.0f}" y1="0" x2="{x100:.0f}" y2="{alto_barras - 14}" stroke="#5A5350" stroke-dasharray="3 3"></line>
    <text x="{x100:.0f}" y="{alto_barras - 2}" fill="#5A5350" font-size="10" text-anchor="middle" font-family="Barlow, sans-serif">100 = promedio del parque · (entre paréntesis: cambio al subir a CDMX)</text>
    {"".join(barras)}
   </svg>
  </div>
  <div style="background:#16110F;color:#FBFAF7;border-radius:8px;padding:12px 14px;display:flex;flex-direction:column;gap:6px">
   <div class="cond" style="font-weight:700;font-size:15px;letter-spacing:.1em;color:#F2504B">LECTURA DE SCOUT</div>
   <div style="font-size:13px;line-height:1.45">{escape(d["scout"])}</div>
  </div>
  <div style="margin-top:auto;display:flex;justify-content:space-between;font-size:11px;color:#5A5350">
   <div>Modelo Stuff+ LMB · 3 temporadas · 100 = promedio del parque</div><div>Hackathon ISAC 2026</div>
  </div>
 </div>
</div>
</div>
<div class="botones">
 <button type="button" id="voltear" style="background:#16110F;color:#FBFAF7">Voltear tarjeta</button>
 <button type="button" id="bajar" style="background:#B3121E;color:#FBFAF7">Descargar PNG</button>
</div>
<script>
var cara = 'frente';
document.getElementById('voltear').onclick = function () {{
  var caja = document.getElementById('caja');
  caja.classList.remove('gira'); void caja.offsetWidth; caja.classList.add('gira');
  setTimeout(function () {{
    document.getElementById(cara).classList.add('oculta');
    cara = cara === 'frente' ? 'reverso' : 'frente';
    document.getElementById(cara).classList.remove('oculta');
  }}, 175);
}};
document.getElementById('bajar').onclick = function () {{
  if (typeof html2canvas === 'undefined') {{ return; }}
  html2canvas(document.getElementById(cara), {{scale: 2, backgroundColor: null}}).then(function (c) {{
    var a = document.createElement('a');
    a.download = {json.dumps(re.sub(r"[^A-Za-z0-9_-]", "_", d["archivo"]))} + '_' + cara + '.png';
    a.href = c.toDataURL('image/png'); a.click();
  }});
}};
</script>
</body></html>"""
