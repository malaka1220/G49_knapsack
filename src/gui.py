import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import queue
import time
import csv
import sys
import random

GA_NAME = "Genetic Algorithm"
MA_NAME = "Memetic Algorithm"
SERIES_COLORS = ["#23866A", "#315C9B", "#E56B6F"]

# (key, label, kind, minimum, maximum, default)
# The keys must match exactly what the solvers expect in data["settings"].
COMMON_SETTINGS = [
    ("population_size", "Population Size", int, 2, None, 100),
    ("max_generations", "Generations", int, 1, None, 200),
    ("crossover_rate", "Crossover Rate (0-1)", float, 0.0, 1.0, 0.8),
    ("mutation_rate", "Mutation Rate (0-1)", float, 0.0, 1.0, 0.05),
    ("tournament_size", "Tournament Size", int, 1, None, 3),
    ("elitism_count", "Elitism Count", int, 0, None, 2),
    ("stagnation_limit", "Stagnation Limit", int, 1, None, 50),
]

MA_SETTINGS = [
    ("local_search_rate", "Local Search Rate (0-1)", float, 0.0, 1.0, 0.2),
    ("local_search_steps", "Local Search Steps", int, 1, None, 20),
]


class RunStopped(Exception):
    """Raised inside the progress callback when the user presses Stop."""


class KnapsackGUI:
    """
    Knapsack GUI.

    Connection with main.py:
      on_solve(data)    -> dict with total_weight, total_value,
                           quantities, generations_run
      on_compare(data)  -> {"Genetic Algorithm": {...},
                            "Memetic Algorithm": {...}}

      data["settings"]     dict with the keys listed above, plus
                           "local_search" (True/False) for the MA
      data["seed"]         int (generated here if the field is empty)
      data["on_progress"]  callable(generation, best_value, algorithm=None)
                           called by the algorithms to update the live
                           chart, the progress bar and the log.

    Stop button: the next time an algorithm calls on_progress, a
    RunStopped exception is raised, which ends the run cleanly.
    """

    def __init__(self, root, on_solve=None, on_compare=None):
        self.root = root
        self.on_solve = on_solve
        self.on_compare = on_compare

        self.root.title("Knapsack Optimizer")
        self.root.geometry("950x800")
        self.root.minsize(800, 500)
        self.root.configure(bg="#F4F6FA")

        self.items = []
        self.last_results = None
        self.result_queue = queue.Queue()
        self.stop_event = threading.Event()
        self.is_running = False

        # Data about the current / last run
        self.series = []          # list of {"name", "points", "best"}
        self.compare_mode = False
        self.run_name = ""
        self.run_info = {}

        self.setting_entries = {}
        self.local_search_var = tk.BooleanVar(value=True)

        self.setup_style()
        self.create_scroll_area()
        self.create_widgets()

        self.root.after(100, self.check_queue)

    # ------------------------------------------------------------------
    # Style
    # ------------------------------------------------------------------
    def setup_style(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure(
            "Treeview",
            background="white",
            foreground="#263248",
            rowheight=28,
            fieldbackground="white",
            font=("Segoe UI", 10)
        )

        style.configure(
            "Treeview.Heading",
            background="#E8EDF5",
            foreground="#263248",
            font=("Segoe UI", 10, "bold")
        )

        style.configure("TCombobox", padding=7)

        style.configure(
            "Custom.Horizontal.TProgressbar",
            troughcolor="#E8EDF5",
            background="#23866A",
            thickness=15
        )

    # ------------------------------------------------------------------
    # Scrollable area
    # ------------------------------------------------------------------
    def create_scroll_area(self):
        self.canvas = tk.Canvas(
            self.root,
            bg="#F4F6FA",
            highlightthickness=0
        )
        self.scrollbar = ttk.Scrollbar(
            self.root,
            orient="vertical",
            command=self.canvas.yview
        )
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.scroll_frame = tk.Frame(self.canvas, bg="#F4F6FA")
        self.canvas_window = self.canvas.create_window(
            (0, 0), window=self.scroll_frame, anchor="nw"
        )

        self.scroll_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(
                scrollregion=self.canvas.bbox("all")
            )
        )

        self.canvas.bind(
            "<Configure>",
            lambda e: self.canvas.itemconfig(
                self.canvas_window, width=e.width
            )
        )

        self.root.bind_all("<MouseWheel>", self.on_mousewheel)
        self.root.bind_all("<Button-4>", self.on_mousewheel)
        self.root.bind_all("<Button-5>", self.on_mousewheel)

    def on_mousewheel(self, event):
        # Tables and the log box scroll themselves
        if isinstance(event.widget, (ttk.Treeview, tk.Text)):
            return

        if event.num == 4:
            self.canvas.yview_scroll(-1, "units")
        elif event.num == 5:
            self.canvas.yview_scroll(1, "units")
        elif sys.platform == "darwin":
            self.canvas.yview_scroll(int(-event.delta), "units")
        else:
            self.canvas.yview_scroll(int(-event.delta / 120), "units")

    # ------------------------------------------------------------------
    # Widgets
    # ------------------------------------------------------------------
    def make_section(self, parent, title, size=12, **pack_args):
        frame = tk.LabelFrame(
            parent,
            text=f" {title} ",
            font=("Segoe UI", size, "bold"),
            bg="white",
            fg="#243B63",
            padx=15,
            pady=10
        )
        frame.pack(**pack_args)
        return frame

    def make_button(self, parent, text, command, bg, **kwargs):
        options = dict(
            text=text,
            command=command,
            bg=bg,
            fg="white",
            activeforeground="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2"
        )
        options.update(kwargs)
        return tk.Button(parent, **options)

    def make_setting_field(self, parent, key, label, default, row, column):
        """A small label above an entry, stored in self.setting_entries."""
        tk.Label(
            parent, text=label, bg="white", fg="#526078",
            font=("Segoe UI", 9)
        ).grid(row=row, column=column, sticky="w", padx=8)

        entry = ttk.Entry(parent, width=16)
        entry.insert(0, str(default))
        entry.grid(row=row + 1, column=column, padx=8, pady=(0, 6))

        self.setting_entries[key] = entry
        return entry

    def create_widgets(self):

        # Header
        header = tk.Frame(self.scroll_frame, bg="#243B63", height=90)
        header.pack(fill="x")

        tk.Label(
            header,
            text="KNAPSACK OPTIMIZER",
            font=("Segoe UI", 23, "bold"),
            bg="#243B63",
            fg="white"
        ).pack(pady=(18, 0))

        tk.Label(
            header,
            text="Intelligent Optimization System",
            font=("Segoe UI", 10),
            bg="#243B63",
            fg="#D8E3F5"
        ).pack(pady=(0, 10))

        # Main container
        main = tk.Frame(
            self.scroll_frame,
            bg="#F4F6FA",
            padx=30,
            pady=15
        )
        main.pack(fill="both", expand=True)

        # ---------------- Problem Settings ----------------
        settings = self.make_section(
            main, "Problem Settings",
            fill="x", pady=(0, 12)
        )

        tk.Label(
            settings, text="Capacity:", bg="white",
            font=("Segoe UI", 10)
        ).grid(row=0, column=0, sticky="w", padx=8)

        self.capacity_entry = ttk.Entry(settings, width=15)
        self.capacity_entry.grid(row=1, column=0, padx=8, pady=5)

        tk.Label(
            settings, text="Knapsack Type:", bg="white",
            font=("Segoe UI", 10)
        ).grid(row=0, column=1, sticky="w", padx=8)

        self.variant = ttk.Combobox(
            settings,
            values=["01", "unbounded"],
            state="readonly",
            width=17
        )
        self.variant.current(0)
        self.variant.grid(row=1, column=1, padx=8, pady=5)

        tk.Label(
            settings, text="Algorithm:", bg="white",
            font=("Segoe UI", 10)
        ).grid(row=0, column=2, sticky="w", padx=8)

        self.algorithm = ttk.Combobox(
            settings,
            values=[GA_NAME, MA_NAME],
            state="readonly",
            width=22
        )
        self.algorithm.current(0)
        self.algorithm.grid(row=1, column=2, padx=8, pady=5)

        tk.Label(
            settings,
            text="Tip: 'Solve' runs the chosen algorithm. "
                 "'Compare' runs both side by side.",
            bg="white", fg="#68758A", font=("Segoe UI", 9)
        ).grid(row=2, column=0, columnspan=3, sticky="w",
               padx=8, pady=(4, 0))

        # ---------------- Algorithm Settings ----------------
        algo = self.make_section(
            main, "Algorithm Settings",
            fill="x", pady=(0, 12)
        )

        # Common parameters (both algorithms), 4 per row
        for index, (key, label, _kind, _lo, _hi, default) in enumerate(
            COMMON_SETTINGS
        ):
            self.make_setting_field(
                algo, key, label, default,
                row=(index // 4) * 2, column=index % 4
            )

        # Seed goes in the next free slot of the common block
        seed_index = len(COMMON_SETTINGS)
        self.make_setting_field(
            algo, "seed", "Seed (empty = random)", "",
            row=(seed_index // 4) * 2, column=seed_index % 4
        )

        # Memetic-only parameters
        tk.Label(
            algo, text="Memetic Algorithm only",
            bg="white", fg="#243B63", font=("Segoe UI", 10, "bold")
        ).grid(row=4, column=0, columnspan=4, sticky="w",
               padx=8, pady=(6, 2))

        for index, (key, label, _kind, _lo, _hi, default) in enumerate(
            MA_SETTINGS
        ):
            self.make_setting_field(
                algo, key, label, default, row=5, column=index
            )

        tk.Checkbutton(
            algo, text="Use local search",
            variable=self.local_search_var,
            bg="white", activebackground="white",
            font=("Segoe UI", 10)
        ).grid(row=6, column=0, columnspan=2, sticky="w",
               padx=8, pady=(0, 4))

        self.make_button(
            algo, "Reset to Defaults", self.reset_settings, "#526078",
            padx=8, pady=3
        ).grid(row=6, column=3, sticky="e", padx=8)

        tk.Label(
            algo,
            text="Untick 'Use local search' to make the Memetic "
                 "Algorithm behave like a plain Genetic Algorithm.",
            bg="white", fg="#68758A", font=("Segoe UI", 9)
        ).grid(row=7, column=0, columnspan=4, sticky="w", padx=8)

        # ---------------- Items ----------------
        item_frame = self.make_section(
            main, "Items",
            fill="both", expand=True, pady=(0, 12)
        )

        inputs = tk.Frame(item_frame, bg="white")
        inputs.pack(fill="x", pady=5)

        self.name_entry = self.make_input(inputs, "Item Name", 0)
        self.weight_entry = self.make_input(inputs, "Weight", 1)
        self.value_entry = self.make_input(inputs, "Value", 2)

        # Press Enter in any field to add the item
        for entry in (self.name_entry, self.weight_entry,
                      self.value_entry):
            entry.bind("<Return>", lambda e: self.add_item())

        self.add_button = self.make_button(
            inputs, "+ Add Item", self.add_item, "#315C9B",
            activebackground="#244675",
            font=("Segoe UI", 10, "bold"), padx=15, pady=8
        )
        self.add_button.grid(row=1, column=3, padx=10)

        columns = ("name", "weight", "value")

        self.item_table = ttk.Treeview(
            item_frame, columns=columns,
            show="headings", height=5
        )
        self.item_table.heading("name", text="Item Name")
        self.item_table.heading("weight", text="Weight")
        self.item_table.heading("value", text="Value")
        self.item_table.column("name", width=250)
        self.item_table.column("weight", width=150, anchor="center")
        self.item_table.column("value", width=150, anchor="center")
        self.item_table.pack(fill="both", expand=True, pady=8)

        item_buttons = tk.Frame(item_frame, bg="white")
        item_buttons.pack(fill="x")

        self.item_count_label = tk.Label(
            item_buttons, text="Items: 0", bg="white", fg="#526078",
            font=("Segoe UI", 9)
        )
        self.item_count_label.pack(side="left")

        self.remove_button = self.make_button(
            item_buttons, "Remove Selected Item",
            self.remove_item, "#E56B6F"
        )
        self.remove_button.pack(side="right")

        self.clear_items_button = self.make_button(
            item_buttons, "Clear All Items",
            self.clear_items, "#B4474C"
        )
        self.clear_items_button.pack(side="right", padx=(0, 8))

        self.load_csv_button = self.make_button(
            item_buttons, "Load Items from CSV",
            self.load_items_csv, "#526078"
        )
        self.load_csv_button.pack(side="right", padx=(0, 8))

        # ---------------- Solve / Compare / Stop ----------------
        buttons = tk.Frame(main, bg="#F4F6FA")
        buttons.pack(fill="x", pady=(0, 10))

        self.solve_button = self.make_button(
            buttons, "SOLVE KNAPSACK", self.solve, "#23866A",
            activebackground="#19664F",
            font=("Segoe UI", 11, "bold"), pady=11
        )
        self.solve_button.pack(
            side="left", fill="x", expand=True, padx=(0, 5)
        )

        self.compare_button = self.make_button(
            buttons, "COMPARE ALGORITHMS", self.compare_algorithms,
            "#315C9B", activebackground="#244675",
            font=("Segoe UI", 11, "bold"), pady=11
        )
        self.compare_button.pack(
            side="left", fill="x", expand=True, padx=5
        )

        self.stop_button = self.make_button(
            buttons, "STOP", self.stop_run, "#C0392B",
            activebackground="#962D22", state="disabled",
            font=("Segoe UI", 11, "bold"), pady=11
        )
        self.stop_button.pack(
            side="left", fill="x", expand=True, padx=(5, 0)
        )

        # ---------------- Progress ----------------
        progress_frame = self.make_section(
            main, "Optimization Progress", 11,
            fill="x", pady=(0, 10)
        )

        self.status_label = tk.Label(
            progress_frame, text="Ready to solve.",
            bg="white", fg="#68758A", font=("Segoe UI", 10)
        )
        self.status_label.pack(anchor="w")

        self.progress_bar = ttk.Progressbar(
            progress_frame,
            style="Custom.Horizontal.TProgressbar",
            orient="horizontal",
            mode="determinate",
            maximum=100
        )
        self.progress_bar.pack(fill="x", pady=7)

        self.progress_info = tk.Label(
            progress_frame,
            text="Generation: 0 | Best Value: 0",
            bg="white", fg="#526078", font=("Segoe UI", 9)
        )
        self.progress_info.pack(anchor="w")

        # Live chart
        tk.Label(
            progress_frame,
            text="Best value per generation (live)",
            bg="white", fg="#243B63", font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", pady=(8, 2))

        self.chart = tk.Canvas(
            progress_frame, height=230, bg="white",
            highlightthickness=1, highlightbackground="#D5DCE8"
        )
        self.chart.pack(fill="x")
        self.chart.bind("<Configure>", lambda e: self.draw_chart())

        # Log
        log_header = tk.Frame(progress_frame, bg="white")
        log_header.pack(fill="x", pady=(8, 2))

        tk.Label(
            log_header, text="Solving log",
            bg="white", fg="#243B63", font=("Segoe UI", 10, "bold")
        ).pack(side="left")

        self.make_button(
            log_header, "Clear Log", self.clear_log, "#526078",
            padx=8, pady=2
        ).pack(side="right")

        log_box = tk.Frame(progress_frame, bg="white")
        log_box.pack(fill="x")

        self.log_text = tk.Text(
            log_box, height=7, state="disabled", wrap="word",
            font=("Consolas", 9), bg="#F8FAFD", fg="#263248",
            relief="flat", highlightthickness=1,
            highlightbackground="#D5DCE8"
        )
        log_scroll = ttk.Scrollbar(
            log_box, orient="vertical", command=self.log_text.yview
        )
        self.log_text.configure(yscrollcommand=log_scroll.set)
        log_scroll.pack(side="right", fill="y")
        self.log_text.pack(side="left", fill="x", expand=True)

        # ---------------- Results ----------------
        self.result_frame = self.make_section(
            main, "Results", fill="x"
        )

        self.result_label = tk.Label(
            self.result_frame,
            text="Your results will appear here.",
            bg="white", fg="#68758A", font=("Segoe UI", 10),
            justify="left", anchor="w"
        )
        self.result_label.pack(fill="x", pady=5)

        # Comparison table (shown only after a comparison)
        self.compare_frame = tk.Frame(self.result_frame, bg="white")

        tk.Label(
            self.compare_frame,
            text="Side-by-side comparison",
            bg="white", fg="#243B63", font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", pady=(0, 3))

        self.compare_table = ttk.Treeview(
            self.compare_frame,
            columns=("metric", "ga", "ma"),
            show="headings", height=7
        )
        self.compare_table.heading("metric", text="Metric")
        self.compare_table.heading("ga", text=GA_NAME)
        self.compare_table.heading("ma", text=MA_NAME)
        self.compare_table.column("metric", width=220)
        self.compare_table.column("ga", width=220, anchor="center")
        self.compare_table.column("ma", width=220, anchor="center")
        self.compare_table.pack(fill="x")

        # Chosen items table
        self.items_result_frame = tk.Frame(
            self.result_frame, bg="white"
        )
        self.items_result_frame.pack(fill="x", pady=(8, 0))

        self.items_result_title = tk.Label(
            self.items_result_frame,
            text="Selected items",
            bg="white", fg="#243B63", font=("Segoe UI", 10, "bold")
        )
        self.items_result_title.pack(anchor="w", pady=(0, 3))

        self.result_items_table = ttk.Treeview(
            self.items_result_frame,
            columns=("name", "qty", "weight", "value", "subtotal"),
            show="headings", height=6
        )
        self.configure_single_items_table()
        self.result_items_table.pack(fill="x")

        self.export_button = self.make_button(
            self.result_frame, "Export Results to CSV",
            self.export_results, "#526078", state="disabled"
        )
        self.export_button.pack(anchor="e", pady=(8, 5))

    def make_input(self, parent, label, column):
        frame = tk.Frame(parent, bg="white")
        frame.grid(row=0, column=column, padx=8)

        tk.Label(
            frame, text=label, bg="white", fg="#526078",
            font=("Segoe UI", 9)
        ).pack(anchor="w")

        entry = ttk.Entry(frame, width=18)
        entry.pack(pady=5)

        return entry

    # ------------------------------------------------------------------
    # Items
    # ------------------------------------------------------------------
    def update_item_count(self):
        self.item_count_label.config(text=f"Items: {len(self.items)}")

    def add_item(self):
        # The Enter key still works while the buttons are disabled
        if self.is_running:
            return

        name = self.name_entry.get().strip()

        try:
            if not name:
                raise ValueError("Item name cannot be empty.")

            try:
                weight = int(self.weight_entry.get())
            except ValueError:
                raise ValueError("Weight must be a whole number.")

            try:
                value = int(self.value_entry.get())
            except ValueError:
                raise ValueError("Value must be a whole number.")

            if weight <= 0:
                raise ValueError("Weight must be positive.")

            if value < 0:
                raise ValueError("Value cannot be negative.")

        except ValueError as error:
            messagebox.showerror("Invalid Item", str(error))
            return

        self.items.append(
            {"name": name, "weight": weight, "value": value}
        )

        self.item_table.insert(
            "", "end", values=(name, weight, value)
        )
        self.update_item_count()

        self.name_entry.delete(0, tk.END)
        self.weight_entry.delete(0, tk.END)
        self.value_entry.delete(0, tk.END)
        self.name_entry.focus_set()

    def remove_item(self):
        if self.is_running:
            return

        selected = self.item_table.selection()

        if not selected:
            messagebox.showwarning(
                "No Selection", "Please select an item first."
            )
            return

        # Delete from the end so indexes stay correct
        indexes = sorted(
            (self.item_table.index(row) for row in selected),
            reverse=True
        )
        for row in selected:
            self.item_table.delete(row)
        for index in indexes:
            del self.items[index]
        self.update_item_count()

    def clear_items(self):
        if self.is_running:
            return

        if not self.items:
            messagebox.showinfo("No Items", "The item list is already empty.")
            return

        if not messagebox.askyesno(
            "Clear All Items",
            f"Remove all {len(self.items)} items from the list?"
        ):
            return

        self.items.clear()
        for row in self.item_table.get_children():
            self.item_table.delete(row)
        self.update_item_count()

    @staticmethod
    def parse_whole_number(text):
        """'12' or '12.0' -> 12. Raises ValueError for anything else."""
        text = text.strip()
        try:
            return int(text)
        except ValueError:
            number = float(text)        # may raise ValueError
            if not number.is_integer():
                raise ValueError("not a whole number")
            return int(number)

    def load_items_csv(self):
        """Load items from a CSV file with columns: name, weight, value.

        A header row is optional. Loaded items are added to the list;
        use 'Clear All Items' first to replace the current list.
        """
        if self.is_running:
            return

        file_path = filedialog.askopenfilename(
            title="Load Items from CSV",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
        )
        if not file_path:
            return

        loaded = []
        problems = []

        try:
            with open(
                file_path, "r", newline="", encoding="utf-8-sig"
            ) as file:
                sample = file.read(4096)
                file.seek(0)

                try:
                    dialect = csv.Sniffer().sniff(
                        sample, delimiters=",;\t"
                    )
                except csv.Error:
                    dialect = csv.excel

                for line_number, row in enumerate(
                    csv.reader(file, dialect), start=1
                ):
                    if not row or all(not cell.strip() for cell in row):
                        continue

                    if len(row) < 3:
                        problems.append(
                            f"Line {line_number}: expected 3 columns "
                            f"(name, weight, value)."
                        )
                        continue

                    name = row[0].strip()

                    try:
                        weight = self.parse_whole_number(row[1])
                        value = self.parse_whole_number(row[2])
                    except ValueError:
                        # A non-numeric first row is just a header
                        if line_number == 1 and not loaded:
                            continue
                        problems.append(
                            f"Line {line_number}: weight and value "
                            f"must be whole numbers."
                        )
                        continue

                    if not name:
                        problems.append(
                            f"Line {line_number}: item name is empty."
                        )
                    elif weight <= 0:
                        problems.append(
                            f"Line {line_number}: weight must be positive."
                        )
                    elif value < 0:
                        problems.append(
                            f"Line {line_number}: value cannot be negative."
                        )
                    else:
                        loaded.append(
                            {"name": name, "weight": weight,
                             "value": value}
                        )

        except (OSError, UnicodeDecodeError, csv.Error) as error:
            messagebox.showerror(
                "Could Not Read File",
                f"The file could not be read:\n{error}"
            )
            return

        if not loaded:
            details = "\n".join(problems[:5]) or "No data rows were found."
            messagebox.showerror(
                "No Items Loaded",
                "No valid items were found in the file.\n"
                "Expected columns: name, weight, value.\n\n" + details
            )
            return

        for item in loaded:
            self.items.append(item)
            self.item_table.insert(
                "", "end",
                values=(item["name"], item["weight"], item["value"])
            )
        self.update_item_count()
        self.log(f"Loaded {len(loaded)} items from {file_path}")

        if problems:
            shown = "\n".join(problems[:8])
            extra = (
                f"\n...and {len(problems) - 8} more."
                if len(problems) > 8 else ""
            )
            messagebox.showwarning(
                "Some Rows Were Skipped",
                f"Loaded {len(loaded)} items. "
                f"Skipped {len(problems)} invalid rows:\n\n"
                f"{shown}{extra}"
            )

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def reset_settings(self):
        if self.is_running:
            return

        for key, _label, _kind, _lo, _hi, default in (
            COMMON_SETTINGS + MA_SETTINGS
        ):
            entry = self.setting_entries[key]
            entry.delete(0, tk.END)
            entry.insert(0, str(default))

        self.setting_entries["seed"].delete(0, tk.END)
        self.local_search_var.set(True)

    def read_setting(self, key, label, kind, minimum, maximum, default):
        """Read and validate one number field with a friendly message."""
        text = self.setting_entries[key].get().strip()
        kind_text = "a whole number" if kind is int else "a number"

        try:
            value = kind(text)
        except ValueError:
            raise ValueError(
                f"{label} must be {kind_text} (for example {default})."
            )

        if minimum is not None and value < minimum:
            raise ValueError(f"{label} must be at least {minimum}.")

        if maximum is not None and value > maximum:
            raise ValueError(f"{label} must be at most {maximum}.")

        return value

    def read_settings(self, include_memetic):
        settings = {}

        for key, label, kind, lo, hi, default in COMMON_SETTINGS:
            settings[key] = self.read_setting(
                key, label, kind, lo, hi, default
            )

        population = settings["population_size"]
        if settings["tournament_size"] > population:
            raise ValueError(
                "Tournament Size cannot be larger than Population Size."
            )
        if settings["elitism_count"] >= population:
            raise ValueError(
                "Elitism Count must be smaller than Population Size."
            )

        settings["local_search"] = bool(self.local_search_var.get())

        if include_memetic:
            for key, label, kind, lo, hi, default in MA_SETTINGS:
                settings[key] = self.read_setting(
                    key, label, kind, lo, hi, default
                )
        else:
            # Not used by the GA; still send valid defaults if the field
            # holds something readable.
            for key, label, kind, lo, hi, default in MA_SETTINGS:
                try:
                    settings[key] = self.read_setting(
                        key, label, kind, lo, hi, default
                    )
                except ValueError:
                    settings[key] = default

        return settings

    def read_seed(self):
        text = self.setting_entries["seed"].get().strip()

        if not text:
            return random.randrange(2 ** 32), True

        try:
            seed = int(text)
        except ValueError:
            raise ValueError(
                "Seed must be a whole number, or empty for a random seed."
            )

        if seed < 0:
            raise ValueError("Seed cannot be negative.")

        return seed, False

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------
    def get_problem_data(self, compare=False):
        try:
            try:
                capacity = int(self.capacity_entry.get())
            except ValueError:
                raise ValueError(
                    "Capacity must be a whole number (e.g. 50)."
                )

            if capacity <= 0:
                raise ValueError("Capacity must be positive.")

            if not self.items:
                raise ValueError("Please add at least one item.")

            uses_memetic = compare or self.algorithm.get() == MA_NAME
            settings = self.read_settings(include_memetic=uses_memetic)
            seed, generated = self.read_seed()

        except ValueError as error:
            messagebox.showerror("Invalid Input", str(error))
            return None

        return {
            "items": [dict(item) for item in self.items],
            "capacity": capacity,
            "variant": self.variant.get(),
            "algorithm": self.algorithm.get(),
            "settings": settings,
            "seed": seed,
            "seed_generated": generated
        }

    # ------------------------------------------------------------------
    # Progress, chart and log
    # ------------------------------------------------------------------
    def progress_callback(self, generation, best_value, algorithm=None):
        """Called from the worker thread by the algorithms."""
        if self.stop_event.is_set():
            raise RunStopped()
        self.result_queue.put(
            ("progress", generation, best_value, algorithm)
        )

    def log(self, message):
        stamp = time.strftime("%H:%M:%S")
        self.log_text.config(state="normal")
        self.log_text.insert("end", f"[{stamp}] {message}\n")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def clear_log(self):
        self.log_text.config(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.config(state="disabled")

    def find_series(self, name):
        for series in self.series:
            if series["name"] == name:
                return series
        return None

    def handle_progress(self, generation, best_value, algorithm=None):
        # Each progress message says which algorithm sent it, so every
        # algorithm gets its own curve (curves can never merge).
        name = algorithm or self.run_name

        current = self.find_series(name)
        if current is None:
            current = {"name": name, "points": [], "best": None}
            self.series.append(current)
            self.log(f"{name}: started.")

        current["points"].append((generation, best_value))

        if current["best"] is None or best_value > current["best"]:
            current["best"] = best_value
            self.log(
                f"{name}: generation {generation}, "
                f"new best value = {best_value}"
            )

        # Progress bar = generation / max_generations
        max_generations = self.run_info.get("max_generations") or 0
        if max_generations > 0:
            percent = min(100.0, generation / max_generations * 100)
            self.progress_bar["value"] = percent

        self.progress_info.config(
            text=(
                f"{name} | Generation: {generation}"
                f"/{max_generations} | Best Value: {best_value}"
            )
        )

    def draw_chart(self):
        c = self.chart
        c.delete("all")

        width = c.winfo_width()
        height = c.winfo_height()
        if width < 120 or height < 80:
            return

        left, right, top, bottom = 60, 15, 15, 35
        plot_w = width - left - right
        plot_h = height - top - bottom

        points = [p for s in self.series for p in s["points"]]

        if not points:
            c.create_text(
                width / 2, height / 2,
                text="The chart appears when optimization starts.",
                fill="#68758A", font=("Segoe UI", 10)
            )
            return

        min_g = min(p[0] for p in points)
        max_g = max(p[0] for p in points)
        min_v = min(p[1] for p in points)
        max_v = max(p[1] for p in points)

        if max_g == min_g:
            max_g = min_g + 1
        if max_v == min_v:
            max_v = min_v + 1

        def to_x(g):
            return left + (g - min_g) / (max_g - min_g) * plot_w

        def to_y(v):
            return top + plot_h - (v - min_v) / (max_v - min_v) * plot_h

        # Grid and Y labels
        for i in range(5):
            value = min_v + (max_v - min_v) * i / 4
            y = to_y(value)
            c.create_line(left, y, left + plot_w, y, fill="#E8EDF5")
            c.create_text(
                left - 6, y, text=f"{value:g}", anchor="e",
                fill="#526078", font=("Segoe UI", 8)
            )

        # Axes
        c.create_line(left, top, left, top + plot_h, fill="#526078")
        c.create_line(
            left, top + plot_h, left + plot_w, top + plot_h,
            fill="#526078"
        )

        # X labels
        c.create_text(
            left, top + plot_h + 4, text=f"{min_g:g}",
            anchor="n", fill="#526078", font=("Segoe UI", 8)
        )
        c.create_text(
            left + plot_w, top + plot_h + 4, text=f"{max_g:g}",
            anchor="n", fill="#526078", font=("Segoe UI", 8)
        )
        c.create_text(
            left + plot_w / 2, height - 4, text="Generation",
            anchor="s", fill="#243B63", font=("Segoe UI", 9, "bold")
        )
        c.create_text(
            12, top + plot_h / 2, text="Best Value", angle=90,
            fill="#243B63", font=("Segoe UI", 9, "bold")
        )

        # Curves and legend
        legend_x = left + 10
        for index, s in enumerate(self.series):
            color = SERIES_COLORS[index % len(SERIES_COLORS)]
            coords = []
            for g, v in s["points"]:
                coords.extend([to_x(g), to_y(v)])

            if len(coords) >= 4:
                c.create_line(*coords, fill=color, width=2)
            elif len(coords) == 2:
                c.create_oval(
                    coords[0] - 3, coords[1] - 3,
                    coords[0] + 3, coords[1] + 3,
                    fill=color, outline=color
                )

            c.create_rectangle(
                legend_x, top + 4, legend_x + 12, top + 14,
                fill=color, outline=color
            )
            c.create_text(
                legend_x + 17, top + 9, text=s["name"], anchor="w",
                fill="#263248", font=("Segoe UI", 8)
            )
            legend_x += 17 + 8 * len(s["name"]) + 20

    # ------------------------------------------------------------------
    # Running algorithms
    # ------------------------------------------------------------------
    def solve(self):
        if self.is_running:
            return

        if self.on_solve is None:
            messagebox.showinfo(
                "GUI Ready",
                "The GUI is ready. Algorithm connection "
                "will be added in main.py."
            )
            return

        data = self.get_problem_data(compare=False)
        if data is None:
            return

        data["on_progress"] = self.progress_callback

        self.start_task(
            self.on_solve, data,
            "Solving with " + data["algorithm"],
            compare=False
        )

    def compare_algorithms(self):
        if self.is_running:
            return

        if self.on_compare is None:
            messagebox.showinfo(
                "Comparison",
                "Comparison will be connected in main.py."
            )
            return

        data = self.get_problem_data(compare=True)
        if data is None:
            return

        data["on_progress"] = self.progress_callback

        self.start_task(
            self.on_compare, data,
            "Comparing Genetic and Memetic Algorithms",
            compare=True
        )

    def stop_run(self):
        if not self.is_running:
            return

        self.stop_event.set()
        self.stop_button.config(state="disabled")
        self.status_label.config(text="Stopping...")
        self.log("Stop requested. Waiting for the algorithm to react...")

    def start_task(self, function, data, status, compare):
        self.is_running = True
        self.stop_event.clear()
        self.compare_mode = compare
        self.run_name = data["algorithm"]
        self.series = []

        self.run_info = {
            "mode": "Comparison" if compare else "Single run",
            "algorithm": (
                f"{GA_NAME} vs {MA_NAME}" if compare
                else data["algorithm"]
            ),
            "variant": data["variant"],
            "capacity": data["capacity"],
            "items": data["items"],
            "settings": dict(data["settings"]),
            "seed": data["seed"],
            "max_generations": data["settings"]["max_generations"]
        }

        # Reset display
        self.draw_chart()
        self.progress_bar.stop()
        self.progress_bar.config(mode="determinate")
        self.progress_bar["value"] = 0
        self.status_label.config(text=status + "...")
        self.progress_info.config(
            text=f"Generation: 0/{data['settings']['max_generations']}"
                 f" | Best Value: 0"
        )
        self.result_label.config(
            text="Optimization is running...", fg="#315C9B"
        )
        self.compare_frame.pack_forget()
        self.clear_result_tables()
        self.export_button.config(state="disabled")

        seed_note = (
            f"seed = {data['seed']} (random)" if data["seed_generated"]
            else f"seed = {data['seed']}"
        )
        self.log(
            f"{status}. Capacity = {data['capacity']}, "
            f"type = {data['variant']}, "
            f"items = {len(data['items'])}, {seed_note}."
        )

        self.set_buttons_state("disabled")
        self.stop_button.config(state="normal")

        thread = threading.Thread(
            target=self.run_task, args=(function, data), daemon=True
        )
        thread.start()

    def run_task(self, function, data):
        start_time = time.perf_counter()

        try:
            result = function(data)
            execution_time = time.perf_counter() - start_time
            self.result_queue.put(("done", result, execution_time))

        except RunStopped:
            self.result_queue.put(("stopped",))

        except Exception as error:
            self.result_queue.put(("error", str(error)))

    def check_queue(self):
        progressed = False

        try:
            while True:
                message = self.result_queue.get_nowait()

                if message[0] == "progress":
                    try:
                        self.handle_progress(
                            message[1], message[2], message[3]
                        )
                        progressed = True
                    except (TypeError, ValueError):
                        pass

                elif message[0] == "done":
                    self.finish_run(message[1], message[2])

                elif message[0] == "stopped":
                    self.stopped_run()

                elif message[0] == "error":
                    self.fail_run(message[1])

        except queue.Empty:
            pass

        if progressed:
            self.draw_chart()

        self.root.after(100, self.check_queue)

    def end_run_common(self):
        self.is_running = False
        self.set_buttons_state("normal")
        self.stop_button.config(state="disabled")
        self.progress_bar.stop()
        self.progress_bar.config(mode="determinate")

    def finish_run(self, result, execution_time):
        self.end_run_common()
        self.progress_bar["value"] = 100
        self.status_label.config(
            text="Optimization completed successfully."
        )

        self.last_results = {
            "result": result,
            "execution_time": execution_time,
            "info": self.run_info,
            "history": [
                {"name": s["name"], "points": list(s["points"])}
                for s in self.series
            ]
        }

        self.log(f"Finished in {execution_time:.6f} seconds.")

        self.show_results(result, execution_time)
        self.draw_chart()
        self.export_button.config(state="normal")

    def stopped_run(self):
        self.end_run_common()
        self.status_label.config(text="Stopped by the user.")
        self.result_label.config(
            text="The run was stopped before it finished, "
                 "so there is no final result.",
            fg="#B4474C"
        )
        self.log("Run stopped by the user.")
        self.draw_chart()

    def fail_run(self, error_text):
        self.end_run_common()
        self.progress_bar["value"] = 0
        self.status_label.config(text="Optimization failed.")
        self.result_label.config(
            text="The optimization stopped because of an error.",
            fg="#E56B6F"
        )
        self.log(f"ERROR: {error_text}")

        messagebox.showerror("Solver Error", error_text)

    def set_buttons_state(self, state):
        for button in (
            self.solve_button, self.compare_button, self.add_button,
            self.remove_button, self.clear_items_button,
            self.load_csv_button
        ):
            button.config(state=state)

    # ------------------------------------------------------------------
    # Results display
    # ------------------------------------------------------------------
    def configure_single_items_table(self):
        table = self.result_items_table
        table.configure(
            columns=("name", "qty", "weight", "value", "subtotal"),
            displaycolumns=("name", "qty", "weight", "value", "subtotal")
        )
        table.heading("name", text="Item Name")
        table.heading("qty", text="Quantity")
        table.heading("weight", text="Weight (each)")
        table.heading("value", text="Value (each)")
        table.heading("subtotal", text="Total Value")
        table.column("name", width=220)
        for col in ("qty", "weight", "value", "subtotal"):
            table.column(col, width=130, anchor="center")

    def configure_compare_items_table(self):
        table = self.result_items_table
        table.configure(
            columns=("name", "qty", "weight", "value", "subtotal"),
            displaycolumns=("name", "qty", "subtotal", "weight", "value")
        )
        table.heading("name", text="Item Name")
        table.heading("qty", text="Qty (Genetic)")
        table.heading("subtotal", text="Qty (Memetic)")
        table.heading("weight", text="Weight (each)")
        table.heading("value", text="Value (each)")
        table.column("name", width=220)
        for col in ("qty", "weight", "value", "subtotal"):
            table.column(col, width=130, anchor="center")

    def clear_result_tables(self):
        for row in self.compare_table.get_children():
            self.compare_table.delete(row)
        for row in self.result_items_table.get_children():
            self.result_items_table.delete(row)

    @staticmethod
    def get_quantity(result, index):
        quantities = result.get("quantities")
        try:
            return int(quantities[index])
        except (TypeError, ValueError, IndexError, KeyError):
            return None

    def show_results(self, result, execution_time=0):
        # Comparison result
        if (
            isinstance(result, dict)
            and GA_NAME in result
            and MA_NAME in result
        ):
            self.show_comparison(result, execution_time)
            return

        self.compare_frame.pack_forget()
        self.configure_single_items_table()
        self.items_result_title.config(text="Selected items")

        if not isinstance(result, dict):
            self.result_label.config(text=str(result), fg="#23866A")
            return

        capacity = self.run_info.get("capacity")
        total_weight = result.get("total_weight", "N/A")

        usage = ""
        try:
            usage = f" / {capacity} ({total_weight / capacity:.0%} used)"
        except (TypeError, ZeroDivisionError):
            usage = f" / {capacity}"

        text = (
            f"Algorithm: {self.run_info.get('algorithm')}  |  "
            f"Type: {self.run_info.get('variant')}  |  "
            f"Seed: {self.run_info.get('seed')}\n"
            f"Total Value: {result.get('total_value', 'N/A')}\n"
            f"Total Weight: {total_weight}{usage}\n"
            f"Iterations (generations): "
            f"{result.get('generations_run', 'N/A')}\n"
            f"Execution Time: {execution_time:.6f} seconds"
        )
        self.result_label.config(text=text, fg="#23866A")

        self.fill_items_table_single(result)

    def fill_items_table_single(self, result):
        items = self.run_info.get("items", [])

        for index, item in enumerate(items):
            qty = self.get_quantity(result, index)
            if qty is None:
                continue
            if qty > 0:
                self.result_items_table.insert(
                    "", "end",
                    values=(
                        item["name"], qty, item["weight"],
                        item["value"], qty * item["value"]
                    )
                )

        if not self.result_items_table.get_children():
            self.items_result_title.config(
                text="Selected items (none, or quantities not "
                     "provided by the algorithm)"
            )

    @staticmethod
    def algorithm_time(result):
        for key in ("execution_time", "time"):
            if key in result and result[key] is not None:
                try:
                    return f"{float(result[key]):.6f} s"
                except (TypeError, ValueError):
                    return str(result[key])
        return "n/a"

    def show_comparison(self, results, execution_time):
        ga = results[GA_NAME]
        ma = results[MA_NAME]
        capacity = self.run_info.get("capacity")

        def usage(res):
            try:
                return f"{res['total_weight'] / capacity:.0%}"
            except (TypeError, KeyError, ZeroDivisionError):
                return "N/A"

        ga_value = ga.get("total_value")
        ma_value = ma.get("total_value")
        try:
            if ga_value > ma_value:
                winner = GA_NAME
            elif ma_value > ga_value:
                winner = MA_NAME
            else:
                winner = "Tie"
        except TypeError:
            winner = "N/A"

        rows = [
            ("Total Value", ga_value, ma_value),
            ("Total Weight", ga.get("total_weight", "N/A"),
             ma.get("total_weight", "N/A")),
            ("Capacity Used", usage(ga), usage(ma)),
            ("Iterations (generations)", ga.get("generations_run", "N/A"),
             ma.get("generations_run", "N/A")),
            ("Execution Time", self.algorithm_time(ga),
             self.algorithm_time(ma)),
            ("Better Value", "Winner" if winner == GA_NAME else "",
             "Winner" if winner == MA_NAME else ""),
        ]

        for row in self.compare_table.get_children():
            self.compare_table.delete(row)
        for row in rows:
            self.compare_table.insert(
                "", "end",
                values=tuple("N/A" if v is None else v for v in row)
            )

        self.compare_frame.pack(
            fill="x", pady=(0, 8), before=self.items_result_frame
        )

        if winner in ("Tie", "N/A"):
            verdict = winner
        else:
            verdict = winner + " found the better value"

        self.result_label.config(
            text=(
                f"Comparison finished. Result: {verdict}.\n"
                f"Seed (same for both): {self.run_info.get('seed')}  |  "
                f"Total comparison time: {execution_time:.6f} seconds"
            ),
            fg="#23866A"
        )

        # Items chosen by each algorithm
        self.configure_compare_items_table()
        self.items_result_title.config(text="Quantities chosen")
        for index, item in enumerate(self.run_info.get("items", [])):
            qa = self.get_quantity(ga, index)
            qm = self.get_quantity(ma, index)
            if (qa or 0) > 0 or (qm or 0) > 0:
                self.result_items_table.insert(
                    "", "end",
                    values=(
                        item["name"],
                        "N/A" if qa is None else qa,
                        item["weight"],
                        item["value"],
                        "N/A" if qm is None else qm
                    )
                )

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def export_results(self):
        if self.last_results is None:
            messagebox.showwarning(
                "No Results", "There are no results to export."
            )
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv")],
            title="Save Results"
        )

        if not file_path:
            return

        result = self.last_results["result"]
        execution_time = self.last_results["execution_time"]
        info = self.last_results["info"]
        history = self.last_results["history"]

        try:
            with open(
                file_path, "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.writer(file)

                writer.writerow(["Knapsack Optimizer Results"])
                writer.writerow(["Mode", info["mode"]])
                writer.writerow(["Algorithm", info["algorithm"]])
                writer.writerow(["Knapsack Type", info["variant"]])
                writer.writerow(["Capacity", info["capacity"]])
                writer.writerow(["Seed", info.get("seed")])
                writer.writerow(
                    ["Total Execution Time (s)", execution_time]
                )

                writer.writerow([])
                writer.writerow(["Settings"])
                for key, value in info.get("settings", {}).items():
                    writer.writerow([key, value])

                writer.writerow([])
                writer.writerow(["Input Items"])
                writer.writerow(["Name", "Weight", "Value"])
                for item in info["items"]:
                    writer.writerow(
                        [item["name"], item["weight"], item["value"]]
                    )

                if (
                    isinstance(result, dict)
                    and GA_NAME in result
                    and MA_NAME in result
                ):
                    for name in (GA_NAME, MA_NAME):
                        self.write_algorithm_result(
                            writer, name, result[name], info["items"]
                        )
                elif isinstance(result, dict):
                    self.write_algorithm_result(
                        writer, info["algorithm"], result, info["items"]
                    )
                else:
                    writer.writerow([])
                    writer.writerow(["Result", str(result)])

                if history:
                    writer.writerow([])
                    writer.writerow(["Progress History"])
                    writer.writerow(
                        ["Algorithm", "Generation", "Best Value"]
                    )
                    for series in history:
                        for generation, best in series["points"]:
                            writer.writerow(
                                [series["name"], generation, best]
                            )

            self.log(f"Results exported to {file_path}")
            messagebox.showinfo(
                "Export Successful", "Results saved successfully."
            )

        except PermissionError:
            messagebox.showerror(
                "Export Error",
                "Permission denied. The file may be open in another "
                "program, or the folder is read-only."
            )
        except Exception as error:
            messagebox.showerror("Export Error", str(error))

    def write_algorithm_result(self, writer, name, res, items):
        writer.writerow([])
        writer.writerow([name])
        writer.writerow(["Total Weight", res.get("total_weight")])
        writer.writerow(["Total Value", res.get("total_value")])
        writer.writerow(["Generations", res.get("generations_run")])
        writer.writerow(
            ["Algorithm Time", self.algorithm_time(res)]
        )
        writer.writerow(["Quantities", res.get("quantities")])

        writer.writerow(["Item", "Quantity"])
        for index, item in enumerate(items):
            qty = self.get_quantity(res, index)
            if qty:
                writer.writerow([item["name"], qty])


if __name__ == "__main__":
    root = tk.Tk()
    app = KnapsackGUI(root)
    root.mainloop()
