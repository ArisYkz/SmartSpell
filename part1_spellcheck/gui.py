"""
gui.py
Tkinter GUI for spell checker system (with strategy pattern).
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
from part1_spellcheck.strategies import STRATEGIES
from part1_spellcheck.corpus_loader import load_dictionary, load_corpus
from part1_spellcheck.ngram_model import BigramModel


class SpellCheckerGUI:
    def __init__(self, root, dictionary, bigram_model):
        self.root = root
        self.root.title("Spell Checker")
        self.dictionary = dictionary
        self.bigram_model = bigram_model
        self.strategy = None
        self.selected_word = None

        frame = ttk.Frame(root, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)

        # Strategy dropdown
        ttk.Label(frame, text="Correction Strategy:").pack(anchor=tk.W)
        self.strategy_var = tk.StringVar(value="Hybrid")
        self.strategy_box = ttk.Combobox(
            frame,
            textvariable=self.strategy_var,
            values=list(STRATEGIES.keys()),
            state="readonly"
        )
        self.strategy_box.pack(anchor=tk.W, pady=5)
        self.strategy_box.bind("<<ComboboxSelected>>", self.change_strategy)
        self.change_strategy()

        # Editor + right panel
        container = ttk.Frame(frame)
        container.pack(fill=tk.BOTH, expand=True, pady=10)

        # Left: Editor
        left = ttk.Frame(container)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Label(left, text="Editor (max 500 chars):").pack(anchor=tk.W)
        self.editor = scrolledtext.ScrolledText(left, height=15, wrap=tk.WORD)
        self.editor.pack(fill=tk.BOTH, expand=True)
        self.editor.bind("<KeyRelease>", self.limit_chars)
        self.editor.bind("<Button-1>", self.on_click_word)
        ttk.Button(left, text="Check Spelling", command=self.check_spelling).pack(pady=5, anchor=tk.E)

        # Right panel
        right = ttk.Frame(container, width=300)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=10)

        ttk.Label(right, text="Suggestions:").pack(anchor=tk.W, pady=(5, 0))
        self.suggestions = tk.Listbox(right, height=6)
        self.suggestions.pack(fill=tk.X, pady=(0, 10))
        self.suggestions.bind("<<ListboxSelect>>", self.replace_word)

        ttk.Label(right, text="Search Dictionary:").pack(anchor=tk.W)
        search_frame = ttk.Frame(right)
        search_frame.pack(fill=tk.X)
        self.search_entry = ttk.Entry(search_frame)
        self.search_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(search_frame, text="Find", command=self.search_dictionary).pack(side=tk.LEFT, padx=5)
        self.search_result = ttk.Label(right, text="", foreground="blue")
        self.search_result.pack(anchor=tk.W, pady=(2, 10))

        ttk.Label(right, text="Corpus Word List (partial):").pack(anchor=tk.W)
        self.word_list = scrolledtext.ScrolledText(right, height=10, wrap=tk.WORD, state=tk.DISABLED)
        self.word_list.pack(fill=tk.BOTH, expand=True)
        self.load_corpus_words()

    # ==============================
    # Core GUI Logic
    # ==============================

    def change_strategy(self, event=None):
        """Switch correction strategy from dropdown"""
        name = self.strategy_var.get()
        self.strategy = STRATEGIES[name](self.dictionary, self.bigram_model)

    def limit_chars(self, event=None):
        text = self.editor.get("1.0", tk.END)
        if len(text) > 500:
            self.editor.delete("1.0 + 500 chars", tk.END)
            messagebox.showwarning("Limit Reached", "Maximum 500 characters allowed!")

    def check_spelling(self):
        """Highlight all misspelled words"""
        self.suggestions.delete(0, tk.END)
        self.editor.tag_remove("error", "1.0", tk.END)
        self.error_map = {}

        text = self.editor.get("1.0", tk.END).strip()
        words = text.split()

        for word in words:
            if word.lower() not in self.dictionary:
                start_idx = "1.0"
                while True:
                    idx = self.editor.search(rf"\m{word}\M", start_idx, tk.END, regexp=True)
                    if not idx:
                        break
                    end_idx = f"{idx}+{len(word)}c"
                    self.editor.tag_add("error", idx, end_idx)
                    self.editor.tag_config("error", foreground="red")
                    self.error_map[idx] = word
                    start_idx = end_idx

    def on_click_word(self, event):
        """When clicking a word, show suggestions if misspelled"""
        index = self.editor.index(f"@{event.x},{event.y}")
        word = self.editor.get(index + " wordstart", index + " wordend").strip()
        if word and word.lower() not in self.dictionary:
            self.suggestions.delete(0, tk.END)
            prev_words = self.editor.get("1.0", index).split()
            prev_word = prev_words[-1] if prev_words else None
            for suggestion, _ in self.strategy.suggest(word.lower(), prev_word, top_k=5):
                self.suggestions.insert(tk.END, suggestion)
            self.selected_word = (word, index)

    def replace_word(self, event):
        """Replace clicked misspelled word with selected suggestion"""
        if not self.selected_word:
            return
        selection = self.suggestions.curselection()
        if not selection:
            return
        suggestion = self.suggestions.get(selection[0])
        word, index = self.selected_word
        start = self.editor.index(f"{index} wordstart")
        end = self.editor.index(f"{index} wordend")
        self.editor.delete(start, end)
        self.editor.insert(start, suggestion)
        self.check_spelling()

    def search_dictionary(self):
        """Search a word in the corpus dictionary"""
        term = self.search_entry.get().strip().lower()
        if not term:
            self.search_result.config(text="Enter a word to search.")
            return
        if term in self.dictionary:
            freq = self.dictionary[term]
            self.search_result.config(text=f"'{term}' found (freq {freq})")
        else:
            self.search_result.config(text=f"'{term}' NOT found in dictionary.")

    def load_corpus_words(self):
        """Display part of the corpus dictionary in right panel"""
        self.word_list.config(state=tk.NORMAL)
        self.word_list.delete("1.0", tk.END)
        words = sorted(self.dictionary.keys())
        self.word_list.insert("1.0", ", ".join(words[:300]))
        self.word_list.config(state=tk.DISABLED)


if __name__ == "__main__":
    # ✅ Load real dictionary & corpus
    freq_dict = load_dictionary("data/dictionary.pkl")
    tokens = load_corpus("data/corpus.txt")
    bigram = BigramModel(tokens)

    root = tk.Tk()
    app = SpellCheckerGUI(root, freq_dict, bigram)
    root.mainloop()
