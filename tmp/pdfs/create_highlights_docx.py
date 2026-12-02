from pathlib import Path
from docx import Document
from docx.shared import Mm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

root = Path(__file__).resolve().parents[2]
paper = root / 'docs/papers/asoc-paper'
lines = (paper / 'highlights.txt').read_text(encoding='utf-8').splitlines()
assert len(lines) == 5 and all(len(line) <= 85 for line in lines)
doc = Document()
for style in doc.styles:
    for border in list(style.element.iter(qn('w:pBdr'))):
        border.getparent().remove(border)
settings = doc.settings.element
update = OxmlElement('w:updateStyles')
update.set(qn('w:val'), 'false')
settings.append(update)
section = doc.sections[0]
section.page_width, section.page_height = Mm(210), Mm(297)
section.top_margin = section.bottom_margin = Mm(25)
section.left_margin = section.right_margin = Mm(25)
normal = doc.styles['Normal']
normal.font.name = 'Times New Roman'
normal.font.size = Pt(11)
normal.font.color.rgb = RGBColor(0, 0, 0)
normal.paragraph_format.line_spacing = 1.15
title = doc.styles['Title']
title.font.name = 'Times New Roman'
title.font.size = Pt(18)
title.font.bold = True
title.font.color.rgb = RGBColor(0, 0, 0)
title.paragraph_format.space_after = Pt(12)
p = doc.add_paragraph('Highlights', style='Title')
p.runs[0].font.name = 'Times New Roman'
p.runs[0].font.size = Pt(18)
p.runs[0].font.bold = True
p.runs[0].font.color.rgb = RGBColor(0, 0, 0)
borders = OxmlElement('w:pBdr')
for edge in ('top', 'left', 'bottom', 'right', 'between', 'bar'):
    border = OxmlElement('w:' + edge)
    border.set(qn('w:val'), 'nil')
    borders.append(border)
p._p.get_or_add_pPr().append(borders)
subtitle = doc.add_paragraph()
subtitle.add_run('Edge intelligent tutor for on-device learning').italic = True
subtitle.paragraph_format.space_after = Pt(18)
for line in lines:
    p = doc.add_paragraph(line, style='List Bullet')
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.keep_together = True
doc.core_properties.title = 'Highlights for Edge intelligent tutor for on-device learning'
doc.core_properties.author = 'Benjamin Ekow Attabra'
doc.save(paper / 'Highlights.docx')
check = Document(paper / 'Highlights.docx')
assert [p.text for p in check.paragraphs if p.style.name == 'List Bullet'] == lines
print('Created Highlights.docx with bullet lengths:', [len(line) for line in lines])
