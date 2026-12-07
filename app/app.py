"""Road damage classifier: desktop app (CustomTkinter).

Run:  python app.py
Needs final_bundle.pt next to this file (or you will be asked to pick it).
"""
import os
import csv
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk
from PIL import Image

from engine import Engine, overlay

ctk.set_appearance_mode('dark')
ctk.set_default_color_theme('blue')

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
TYPES = ['Normal', 'Crack', 'Pothole']
TYPE_COL = {'Normal': '#2e9e5b', 'Crack': '#d99a00', 'Pothole': '#d9534f'}
SEV_COL = {'Low': '#3f8fd2', 'High': '#d9534f'}
VIEW = 360          # size of the image panels
LOW_CONF = 0.70     # warn if top damage-type probability is below this

NOTE = ('Severity is a prototype and is less reliable than the damage type '
        '(test macro-F1 about 0.73, High precision about 0.44). Treat it as a rough guide. '
        'Heatmaps show where the model looked, not proof that it is right. '
        'Trained on 256 px road-surface patches; other photos may give unreliable results.')


def fit(pil, box=VIEW):
    im = pil.convert('RGB')
    im.thumbnail((box, box))
    return ctk.CTkImage(light_image=im, dark_image=im, size=im.size)


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title('Road Damage Classifier')
        self.geometry('1180x780')
        self.minsize(1000, 700)
        self.engine = None
        self.q = queue.Queue()
        self.cur = None            # current single-image state
        self.rows = []             # batch results
        self.sort_rev = {}
        self.blank = ctk.CTkImage(Image.new('RGBA', (2, 2), (0, 0, 0, 0)), size=(2, 2))
        self._build()
        self._style_tree()
        self.after(100, self._load_engine)
        self.after(100, self._poll)

    # ---------------------------------------------------------------- layout
    def _build(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        side = ctk.CTkFrame(self, width=220, corner_radius=0)
        side.grid(row=0, column=0, sticky='nsw')
        side.grid_propagate(False)
        ctk.CTkLabel(side, text='Road Damage\nClassifier', font=ctk.CTkFont(size=22, weight='bold'),
                     justify='left').pack(anchor='w', padx=18, pady=(22, 4))
        ctk.CTkLabel(side, text='Normal / Crack / Pothole\n+ Low / High severity', justify='left',
                     text_color=('gray35', 'gray70')).pack(anchor='w', padx=18, pady=(0, 20))
        ctk.CTkButton(side, text='Open image', height=38, command=self.open_image).pack(fill='x', padx=18, pady=5)
        ctk.CTkButton(side, text='Open folder (batch)', height=38, command=self.open_folder).pack(fill='x', padx=18, pady=5)
        self.btn_csv = ctk.CTkButton(side, text='Export results CSV', height=38, state='disabled',
                                     fg_color=('gray70', 'gray30'), command=self.export_csv)
        self.btn_csv.pack(fill='x', padx=18, pady=5)
        self.sw = ctk.CTkSwitch(side, text='Dark mode', command=self._toggle_mode)
        self.sw.select()
        self.sw.pack(anchor='w', padx=18, pady=(22, 0))
        self.status = ctk.CTkLabel(side, text='Starting...', wraplength=180, justify='left',
                                   text_color=('gray35', 'gray70'))
        self.status.pack(side='bottom', anchor='w', padx=18, pady=16)

        main = ctk.CTkFrame(self, fg_color='transparent')
        main.grid(row=0, column=1, sticky='nsew', padx=14, pady=12)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(0, weight=1)
        self.tabs = ctk.CTkTabview(main)
        self.tabs.grid(row=0, column=0, sticky='nsew')
        self._build_single(self.tabs.add('Single image'))
        self._build_batch(self.tabs.add('Batch'))
        ctk.CTkLabel(main, text=NOTE, wraplength=860, justify='left', font=ctk.CTkFont(size=11),
                     text_color=('gray35', 'gray65')).grid(row=1, column=0, sticky='w', pady=(8, 0))

    def _build_single(self, t):
        t.grid_columnconfigure(0, weight=3)
        t.grid_columnconfigure(1, weight=2)
        t.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(t, fg_color='transparent')
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 10))
        left.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkLabel(left, text='Image', font=ctk.CTkFont(weight='bold')).grid(row=0, column=0, pady=(4, 2))
        ctk.CTkLabel(left, text='Heatmap (Grad-CAM)', font=ctk.CTkFont(weight='bold')).grid(row=0, column=1, pady=(4, 2))
        kw = dict(width=VIEW, height=VIEW, corner_radius=10, fg_color=('gray85', 'gray20'))
        self.orig_lbl = ctk.CTkLabel(left, text='Open an image to begin', **kw)
        self.orig_lbl.grid(row=1, column=0, padx=5, pady=5)
        self.heat_lbl = ctk.CTkLabel(left, text='', **kw)
        self.heat_lbl.grid(row=1, column=1, padx=5, pady=5)
        self.cam_mode = ctk.CTkSegmentedButton(left, values=['Damage type', 'Severity'],
                                               command=lambda v: self._update_heat())
        self.cam_mode.set('Damage type')
        self.cam_mode.grid(row=2, column=0, columnspan=2, pady=(8, 2))
        self.cam_note = ctk.CTkLabel(left, text='Heatmap: red areas pushed the model toward its answer. Switch between the damage type and the severity score.',
                                     text_color=('gray35', 'gray65'), wraplength=700)
        self.cam_note.grid(row=3, column=0, columnspan=2)

        card = ctk.CTkFrame(t, corner_radius=12)
        card.grid(row=0, column=1, sticky='nsew')
        self.type_badge = ctk.CTkLabel(card, text='-', height=58, corner_radius=10,
                                       font=ctk.CTkFont(size=26, weight='bold'), fg_color=('gray80', 'gray25'))
        self.type_badge.pack(fill='x', padx=16, pady=(16, 8))
        self.sev_badge = ctk.CTkLabel(card, text='Severity: -', height=46, corner_radius=10,
                                      font=ctk.CTkFont(size=19, weight='bold'), fg_color=('gray80', 'gray25'))
        self.sev_badge.pack(fill='x', padx=16, pady=(0, 14))
        ctk.CTkLabel(card, text='Damage type probabilities', anchor='w',
                     font=ctk.CTkFont(weight='bold')).pack(fill='x', padx=16)
        self.bars = {}
        for name in TYPES:
            self.bars[name] = self._bar_row(card, name, TYPE_COL[name])
        ctk.CTkLabel(card, text='Severity score (High)', anchor='w',
                     font=ctk.CTkFont(weight='bold')).pack(fill='x', padx=16, pady=(14, 0))
        self.bars['High'] = self._bar_row(card, 'High', SEV_COL['High'])
        self.sev_note = ctk.CTkLabel(card, text='', anchor='w', justify='left', wraplength=300,
                                     text_color=('gray35', 'gray65'))
        self.sev_note.pack(fill='x', padx=16, pady=(2, 0))
        self.warn = ctk.CTkLabel(card, text='', anchor='w', justify='left', wraplength=300, text_color='#d9534f')
        self.warn.pack(fill='x', padx=16, pady=(10, 0))

    def _bar_row(self, parent, name, color):
        row = ctk.CTkFrame(parent, fg_color='transparent')
        row.pack(fill='x', padx=16, pady=3)
        ctk.CTkLabel(row, text=name, width=70, anchor='w').pack(side='left')
        pct = ctk.CTkLabel(row, text='0.0%', width=84, anchor='e')   # packed first so it keeps its space
        pct.pack(side='right')
        bar = ctk.CTkProgressBar(row, progress_color=color)
        bar.set(0)
        bar.pack(side='left', fill='x', expand=True, padx=8)
        return bar, pct

    def _build_batch(self, t):
        t.grid_columnconfigure(0, weight=1)
        t.grid_rowconfigure(2, weight=1)
        self.batch_info = ctk.CTkLabel(t, text='Use "Open folder (batch)" to classify every image in a folder.',
                                       anchor='w')
        self.batch_info.grid(row=0, column=0, sticky='ew', padx=4, pady=(4, 2))
        self.prog = ctk.CTkProgressBar(t)
        self.prog.set(0)
        self.prog.grid(row=1, column=0, sticky='ew', padx=4, pady=(0, 8))
        wrap = ctk.CTkFrame(t, fg_color='transparent')
        wrap.grid(row=2, column=0, sticky='nsew')
        wrap.grid_columnconfigure(0, weight=1)
        wrap.grid_rowconfigure(0, weight=1)
        cols = ('File', 'Type', 'Confidence', 'Severity', 'High score')
        self.tree = ttk.Treeview(wrap, columns=cols, show='headings', selectmode='browse')
        widths = (330, 90, 100, 90, 100)
        for c, w in zip(cols, widths):
            self.tree.heading(c, text=c, command=lambda c=c: self._sort(c))
            self.tree.column(c, width=w, anchor='w' if c == 'File' else 'center')
        sb = ttk.Scrollbar(wrap, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.grid(row=0, column=0, sticky='nsew')
        sb.grid(row=0, column=1, sticky='ns')
        self.tree.bind('<Double-1>', self._tree_open)
        self.batch_sum = ctk.CTkLabel(t, text='Double-click a row to inspect it with its heatmap.', anchor='w',
                                      text_color=('gray35', 'gray65'))
        self.batch_sum.grid(row=3, column=0, sticky='ew', padx=4, pady=(6, 0))

    def _style_tree(self):
        dark = ctk.get_appearance_mode() == 'Dark'
        bg, fg = ('#2b2b2b', '#e6e6e6') if dark else ('#ffffff', '#1a1a1a')
        st = ttk.Style()
        st.theme_use('clam')
        st.configure('Treeview', background=bg, fieldbackground=bg, foreground=fg, rowheight=26, borderwidth=0)
        st.configure('Treeview.Heading', background='#3a3a3a' if dark else '#e5e5e5', foreground=fg,
                     relief='flat', font=('Segoe UI', 10, 'bold'))
        st.map('Treeview', background=[('selected', '#1f6aa5')], foreground=[('selected', '#ffffff')])
        self.tree.tag_configure('high', foreground='#ff8a80' if dark else '#b3261e')

    def _toggle_mode(self):
        ctk.set_appearance_mode('dark' if self.sw.get() else 'light')
        self.after(50, self._style_tree)

    # ---------------------------------------------------------------- model
    def _load_engine(self):
        path = os.path.join(HERE, 'final_bundle.pt')
        if not os.path.exists(path):
            path = filedialog.askopenfilename(title='Select final_bundle.pt',
                                              filetypes=[('Model bundle', '*.pt'), ('All files', '*.*')])
        if not path:
            self.destroy()
            return
        try:
            self.status.configure(text='Loading model...')
            self.update_idletasks()
            self.engine = Engine(path)
            if self.engine.types != TYPES:
                raise ValueError(f'Unexpected class order: {self.engine.types}')
        except Exception as e:
            messagebox.showerror('Could not load the model', str(e))
            self.destroy()
            return
        self.status.configure(text=f'Ready. {len(self.engine.models)}-model ensemble, '
                                   f'severity cut-off {self.engine.thr:.2f}.')

    # ---------------------------------------------------------------- single image
    def open_image(self):
        if not self.engine:
            return
        path = filedialog.askopenfilename(filetypes=[('Images', ' '.join('*' + e for e in IMG_EXT)),
                                                     ('All files', '*.*')])
        if path:
            self.analyze(path)

    def analyze(self, path):
        try:
            pil = Image.open(path).convert('RGB')
        except Exception as e:
            messagebox.showerror('Error', f'Could not open the image:\n{e}')
            return
        self.tabs.set('Single image')
        self.status.configure(text='Analyzing...')
        self.orig_lbl.configure(image=fit(pil), text='')
        self.heat_lbl.configure(image=self.blank, text='Computing heatmap...')

        def job():
            try:
                res = self.engine.predict([pil])[0]
                cams = {'type': self.engine.gradcam(pil, 'type', res['type_idx']),
                        'severity': self.engine.gradcam(pil, 'severity') if res['severity'] else None}
                self.q.put(('single', path, pil, res, cams))
            except Exception as e:
                self.q.put(('error', str(e)))
        threading.Thread(target=job, daemon=True).start()

    def _show_single(self, path, pil, res, cams):
        self.cur = {'pil': pil, 'res': res, 'cams': cams}
        t = res['type']
        self.type_badge.configure(text=t, fg_color=TYPE_COL[t], text_color='white')
        if res['severity']:
            self.sev_badge.configure(text=f"Severity: {res['severity']}", fg_color=SEV_COL[res['severity']],
                                     text_color='white')
        else:
            self.sev_badge.configure(text='No severity (road looks normal)', fg_color=('gray80', 'gray25'),
                                     text_color=('gray20', 'gray80'))
        for name, p in zip(TYPES, res['type_probs']):
            bar, pct = self.bars[name]
            bar.set(p)
            pct.configure(text=f'{p:.1%}')
        bar, pct = self.bars['High']
        bar.set(res['high_prob'])
        pct.configure(text=f"{res['high_prob']:.2f}")
        self.sev_note.configure(text=(f"Cut-off for High is {self.engine.thr:.2f}." if res['severity']
                                      else 'Severity is only shown for Crack or Pothole.'))
        self.warn.configure(text='Low confidence in the damage type. Check the image.'
                            if res['type_conf'] < LOW_CONF else '')
        self._update_heat()
        self.status.configure(text=f'Done: {os.path.basename(path)}')

    def _update_heat(self):
        if not self.cur:
            return
        want_sev = self.cam_mode.get().startswith('Severity')
        cam = self.cur['cams']['severity' if want_sev else 'type']
        if cam is None:
            self.heat_lbl.configure(image=self.blank, text='No severity heatmap\n(road looks normal)')
            return
        self.heat_lbl.configure(image=fit(overlay(self.cur['pil'], cam)), text='')
        if want_sev:
            self.cam_note.configure(text='Red areas pushed the severity score toward High. It does not show what makes an image Low.')
        else:
            self.cam_note.configure(text=f"Red areas supported the prediction: {self.cur['res']['type']}.")

    # ---------------------------------------------------------------- batch
    def open_folder(self):
        if not self.engine:
            return
        folder = filedialog.askdirectory(title='Choose a folder of images')
        if not folder:
            return
        files = sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))
        if not files:
            messagebox.showinfo('No images', 'No image files found in that folder.')
            return
        self.tabs.set('Batch')
        self.tree.delete(*self.tree.get_children())
        self.rows = []
        self.prog.set(0)
        self.btn_csv.configure(state='disabled', fg_color=('gray70', 'gray30'))
        self.batch_info.configure(text=f'{folder}  ({len(files)} images)')
        self.status.configure(text='Running batch...')

        def job():
            n = len(files)
            for i in range(0, n, 16):
                chunk, pils, ok = files[i:i + 16], [], []
                for f in chunk:
                    try:
                        pils.append(Image.open(f).convert('RGB'))
                        ok.append(f)
                    except Exception:
                        self.q.put(('row', {'path': f, 'error': True}))
                try:
                    results = self.engine.predict(pils) if pils else []
                except Exception as e:
                    self.q.put(('error', str(e)))
                    return
                for f, r in zip(ok, results):
                    self.q.put(('row', {'path': f, 'res': r}))
                self.q.put(('prog', min(i + 16, n) / n))
            self.q.put(('done', n))
        threading.Thread(target=job, daemon=True).start()

    def _add_row(self, row):
        self.rows.append(row)
        name = os.path.basename(row['path'])
        if row.get('error'):
            self.tree.insert('', 'end', iid=str(len(self.rows) - 1), values=(name, 'unreadable', '', '', ''))
            return
        r = row['res']
        tags = ('high',) if r['severity'] == 'High' else ()
        self.tree.insert('', 'end', iid=str(len(self.rows) - 1), tags=tags,
                         values=(name, r['type'], f"{r['type_conf']:.1%}", r['severity'] or '-',
                                 f"{r['high_prob']:.2f}" if r['severity'] else '-'))

    def _batch_done(self, n):
        ok = [r['res'] for r in self.rows if 'res' in r]
        counts = {t: sum(1 for r in ok if r['type'] == t) for t in TYPES}
        high = sum(1 for r in ok if r['severity'] == 'High')
        low = sum(1 for r in ok if r['severity'] == 'Low')
        self.batch_sum.configure(text=f"{len(ok)} classified: {counts['Normal']} Normal, {counts['Crack']} Crack, "
                                      f"{counts['Pothole']} Pothole.  Severity: {high} High, {low} Low.  "
                                      f"Double-click a row to inspect it.")
        self.status.configure(text='Batch finished.')
        self.btn_csv.configure(state='normal', fg_color=['#3a7ebf', '#1f538d'])

    def _sort(self, col):
        idx = ('File', 'Type', 'Confidence', 'Severity', 'High score').index(col)
        rev = self.sort_rev[col] = not self.sort_rev.get(col, True)

        def key(iid):
            v = self.tree.item(iid, 'values')[idx]
            try:
                return (0, float(str(v).rstrip('%')))
            except ValueError:
                return (1, str(v).lower())
        items = sorted(self.tree.get_children(), key=key, reverse=rev)
        for i, iid in enumerate(items):
            self.tree.move(iid, '', i)

    def _tree_open(self, _event):
        sel = self.tree.selection()
        if sel:
            row = self.rows[int(sel[0])]
            if not row.get('error'):
                self.analyze(row['path'])

    def export_csv(self):
        if not self.rows:
            return
        path = filedialog.asksaveasfilename(defaultextension='.csv', initialfile='road_damage_results.csv',
                                            filetypes=[('CSV', '*.csv')])
        if not path:
            return
        try:
            with open(path, 'w', newline='', encoding='utf-8') as fh:
                w = csv.writer(fh)
                w.writerow(['file', 'path', 'type', 'type_confidence', 'p_normal', 'p_crack', 'p_pothole',
                            'severity', 'high_score'])
                for row in self.rows:
                    if row.get('error'):
                        w.writerow([os.path.basename(row['path']), row['path'], 'unreadable'])
                        continue
                    r = row['res']
                    w.writerow([os.path.basename(row['path']), row['path'], r['type'], f"{r['type_conf']:.4f}",
                                *[f'{p:.4f}' for p in r['type_probs']], r['severity'] or '',
                                f"{r['high_prob']:.4f}" if r['severity'] else ''])
            self.status.configure(text=f'Saved {os.path.basename(path)}')
        except Exception as e:
            messagebox.showerror('Could not save', str(e))

    # ---------------------------------------------------------------- queue
    def _poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == 'single':
                    self._show_single(*msg[1:])
                elif kind == 'row':
                    self._add_row(msg[1])
                elif kind == 'prog':
                    self.prog.set(msg[1])
                elif kind == 'done':
                    self._batch_done(msg[1])
                elif kind == 'error':
                    self.status.configure(text='Error.')
                    messagebox.showerror('Error', msg[1])
        except queue.Empty:
            pass
        self.after(80, self._poll)


if __name__ == '__main__':
    App().mainloop()
