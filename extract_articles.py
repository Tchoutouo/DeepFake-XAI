import PyPDF2
import os
import sys

articles_dir = r'c:\xampp\htdocs\rf-app\Articles'
output_file = r'c:\xampp\htdocs\rf-app\articles_summary.txt'

with open(output_file, 'w', encoding='utf-8') as out:
    for fname in sorted(os.listdir(articles_dir)):
        if fname.endswith('.pdf'):
            fpath = os.path.join(articles_dir, fname)
            try:
                reader = PyPDF2.PdfReader(fpath)
                out.write(f'\n{"="*80}\n')
                out.write(f'ARTICLE: {fname} ({len(reader.pages)} pages)\n')
                out.write(f'{"="*80}\n\n')
                for i, page in enumerate(reader.pages[:12]):
                    text = page.extract_text() or ''
                    out.write(f'--- Page {i+1} ---\n')
                    out.write(text[:3000])
                    out.write('\n\n')
            except Exception as e:
                out.write(f'ERROR reading {fname}: {e}\n\n')

print(f"Done. Output written to {output_file}")
