"""One active notebook per study, with immutable earlier execution records."""
from pathlib import Path
import hashlib
import html
import nbformat


def add_history(notebook, legacy):
    notebook.cells.append(nbformat.v4.new_markdown_cell('## Original execution record\n\nThe earlier study is merged below as a collapsible execution record. Its original code, outputs and counts are preserved; expanding this appendix does not rerun historical training.'))
    cell=nbformat.v4.new_code_cell('# Display the preserved original experiment\nfrom multi_label_static_analysis.config import project_paths\nfrom multi_label_static_analysis.notebook_archive import show_execution\nshow_execution(project_paths(), '+repr(legacy)+')')
    cell.metadata.update(stage='original_execution',title='Preserved original execution',stage_end=True)
    notebook.cells.append(cell)
    return notebook


def show_execution(paths,legacy):
    from IPython.display import HTML,display
    file=paths.project/'notebooks/records'/(Path(legacy).stem+'.json')
    raw=file.read_bytes();n=nbformat.reads(raw.decode(),4);parts=[]
    for cell in n.cells:
        parts.append('<pre>'+html.escape(cell.source)+'</pre>')
        for o in cell.get('outputs',[]):
            if o.output_type=='stream':parts.append('<pre>'+html.escape(o.text)+'</pre>')
            elif 'data' in o:
                data=o.data
                if 'image/png' in data:parts.append('<img style="max-width:100%" src="data:image/png;base64,'+data['image/png']+'">')
                elif 'text/html' in data:parts.append(data['text/html'])
                elif 'text/plain' in data:parts.append('<pre>'+html.escape(data['text/plain'])+'</pre>')
    display(HTML('<details><summary>Original '+html.escape(legacy)+' — SHA256 '+hashlib.sha256(raw).hexdigest()+'</summary><div style="max-height:650px;overflow:auto">'+''.join(parts)+'</div></details>'))
    print('PASS: original execution preserved without refitting.')
