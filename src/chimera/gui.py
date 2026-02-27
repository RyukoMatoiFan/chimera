import json
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText


class InputListFrame(ttk.Frame):
    def __init__(self, parent: tk.Widget, label: str) -> None:
        super().__init__(parent)
        ttk.Label(self, text=label).pack(anchor="w")
        body = ttk.Frame(self)
        body.pack(fill=tk.BOTH, expand=True)
        self.listbox = tk.Listbox(body, height=5)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        buttons = ttk.Frame(body)
        buttons.pack(side=tk.LEFT, padx=6)
        ttk.Button(buttons, text="Add", command=self._add).pack(fill=tk.X, pady=2)
        ttk.Button(buttons, text="Remove", command=self._remove).pack(fill=tk.X, pady=2)

    def _add(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select files",
            filetypes=[
                ("Model files", "*.safetensors *.pt *.bin"),
                ("All files", "*.*"),
            ],
        )
        for path in paths:
            self.listbox.insert(tk.END, path)

    def _remove(self) -> None:
        selected = list(self.listbox.curselection())
        selected.reverse()
        for idx in selected:
            self.listbox.delete(idx)

    def values(self) -> list[str]:
        return list(self.listbox.get(0, tk.END))


class ToolkitGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Chimera")
        self.geometry("1024x780")
        self.repo_root = Path(__file__).resolve().parents[2]
        self.cli_script = self.repo_root / "chimera_cli.py"
        self._build()

    def _build(self) -> None:
        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True)
        self.merge_tab = self._build_merge_tab(notebook)
        self.apply_tab = self._build_apply_tab(notebook)
        self.extract_tab = self._build_extract_tab(notebook)
        self.convert_tab = self._build_convert_tab(notebook)
        self.inspect_tab = self._build_inspect_tab(notebook)
        self.check_tab = self._build_check_tab(notebook)
        self.search_tab = self._build_search_tab(notebook)
        self.log = ScrolledText(self, height=12)
        self.log.pack(fill=tk.BOTH, expand=False, padx=8, pady=6)

    def _log(self, text: str) -> None:
        self.log.insert(tk.END, text + "\n")
        self.log.see(tk.END)

    def _run(self, cmd: list[str]) -> None:
        self._log(" ".join(cmd))
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                cwd=str(self.repo_root),
            )
            if result.stdout:
                self._log(result.stdout.strip())
            if result.stderr:
                self._log(result.stderr.strip())
            if result.returncode != 0:
                messagebox.showerror(
                    "Error", f"Command failed with code {result.returncode}"
                )
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def _cli_prefix(self) -> list[str]:
        if self.cli_script.exists():
            return [sys.executable, str(self.cli_script)]
        return [sys.executable, "-m", "chimera.cli"]

    def _append_arg(self, cmd: list[str], flag: str, value: str) -> None:
        if value:
            cmd.extend([flag, value])

    def _build_merge_tab(self, notebook: ttk.Notebook) -> ttk.Frame:
        tab = ttk.Frame(notebook)
        notebook.add(tab, text="Merge")
        inputs = InputListFrame(tab, "Inputs")
        inputs.pack(fill=tk.BOTH, expand=False, padx=8, pady=6)
        method_var = tk.StringVar(value="linear")
        weights_var = tk.StringVar(value="")
        density_var = tk.StringVar(value="0.2")
        svd_rank_var = tk.StringVar(value="")
        include_var = tk.StringVar(value="")
        exclude_var = tk.StringVar(value="")
        dtype_var = tk.StringVar(value="")
        output_dtype_var = tk.StringVar(value="")
        output_var = tk.StringVar(value="")
        normalize_var = tk.BooleanVar(value=False)
        union_var = tk.BooleanVar(value=False)
        options = ttk.Frame(tab)
        options.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(options, text="Method").grid(row=0, column=0, sticky="w")
        ttk.Combobox(
            options,
            textvariable=method_var,
            values=[
                "linear",
                "task_arithmetic",
                "ties",
                "dare_linear",
                "dare_ties",
                "della_linear",
                "della",
                "slerp",
                "nuslerp",
                "multislerp",
                "cat",
                "svd",
                "ties_svd",
                "dare_linear_svd",
                "dare_ties_svd",
                "magnitude_prune",
                "magnitude_prune_svd",
            ],
            state="readonly",
        ).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Label(options, text="Weights").grid(row=1, column=0, sticky="w")
        ttk.Entry(options, textvariable=weights_var).grid(
            row=1, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Density").grid(row=2, column=0, sticky="w")
        ttk.Entry(options, textvariable=density_var).grid(
            row=2, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="SVD Rank").grid(row=3, column=0, sticky="w")
        ttk.Entry(options, textvariable=svd_rank_var).grid(
            row=3, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Include").grid(row=4, column=0, sticky="w")
        ttk.Entry(options, textvariable=include_var).grid(
            row=4, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Exclude").grid(row=5, column=0, sticky="w")
        ttk.Entry(options, textvariable=exclude_var).grid(
            row=5, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Dtype").grid(row=6, column=0, sticky="w")
        ttk.Combobox(
            options,
            textvariable=dtype_var,
            values=["", "float16", "bfloat16", "float32"],
            state="readonly",
        ).grid(row=6, column=1, sticky="ew", padx=6)
        ttk.Label(options, text="Output Dtype").grid(row=7, column=0, sticky="w")
        ttk.Combobox(
            options,
            textvariable=output_dtype_var,
            values=["", "float16", "bfloat16", "float32"],
            state="readonly",
        ).grid(row=7, column=1, sticky="ew", padx=6)
        ttk.Checkbutton(options, text="Normalize", variable=normalize_var).grid(
            row=8, column=0, sticky="w"
        )
        ttk.Checkbutton(options, text="Union", variable=union_var).grid(
            row=8, column=1, sticky="w"
        )
        options.columnconfigure(1, weight=1)
        output_frame = ttk.Frame(tab)
        output_frame.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(output_frame, text="Output").pack(side=tk.LEFT)
        ttk.Entry(output_frame, textvariable=output_var).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=6
        )
        ttk.Button(
            output_frame, text="Browse", command=lambda: self._browse_save(output_var)
        ).pack(side=tk.LEFT)
        actions = ttk.Frame(tab)
        actions.pack(fill=tk.X, padx=8, pady=6)
        ttk.Button(
            actions,
            text="Run",
            command=lambda: self._run(
                self._merge_cmd(
                    inputs,
                    method_var,
                    weights_var,
                    density_var,
                    svd_rank_var,
                    include_var,
                    exclude_var,
                    dtype_var,
                    output_dtype_var,
                    output_var,
                    normalize_var,
                    union_var,
                )
            ),
        ).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            actions,
            text="Save Config",
            command=lambda: self._save_config(
                method_var,
                weights_var,
                density_var,
                svd_rank_var,
                include_var,
                exclude_var,
                dtype_var,
                output_dtype_var,
                normalize_var,
                union_var,
            ),
        ).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            actions,
            text="Load Config",
            command=lambda: self._load_config(
                method_var,
                weights_var,
                density_var,
                svd_rank_var,
                include_var,
                exclude_var,
                dtype_var,
                output_dtype_var,
                normalize_var,
                union_var,
            ),
        ).pack(side=tk.LEFT, padx=4)
        return tab

    def _build_apply_tab(self, notebook: ttk.Notebook) -> ttk.Frame:
        tab = ttk.Frame(notebook)
        notebook.add(tab, text="Apply")
        inputs = InputListFrame(tab, "Adapters")
        inputs.pack(fill=tk.BOTH, expand=False, padx=8, pady=6)
        base_var = tk.StringVar(value="")
        output_var = tk.StringVar(value="")
        method_var = tk.StringVar(value="linear")
        weights_var = tk.StringVar(value="")
        density_var = tk.StringVar(value="0.2")
        include_var = tk.StringVar(value="")
        exclude_var = tk.StringVar(value="")
        dtype_var = tk.StringVar(value="")
        output_dtype_var = tk.StringVar(value="")
        scale_var = tk.StringVar(value="1.0")
        normalize_var = tk.BooleanVar(value=False)
        union_var = tk.BooleanVar(value=False)
        self._path_row(tab, "Base", base_var, self._browse_open)
        self._path_row(tab, "Output", output_var, self._browse_save)
        options = ttk.Frame(tab)
        options.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(options, text="Method").grid(row=0, column=0, sticky="w")
        ttk.Combobox(
            options,
            textvariable=method_var,
            values=[
                "linear",
                "task_arithmetic",
                "ties",
                "dare_linear",
                "dare_ties",
                "della_linear",
                "della",
                "slerp",
                "nuslerp",
                "multislerp",
                "cat",
                "svd",
                "ties_svd",
                "dare_linear_svd",
                "dare_ties_svd",
                "magnitude_prune",
                "magnitude_prune_svd",
            ],
            state="readonly",
        ).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Label(options, text="Weights").grid(row=1, column=0, sticky="w")
        ttk.Entry(options, textvariable=weights_var).grid(
            row=1, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Density").grid(row=2, column=0, sticky="w")
        ttk.Entry(options, textvariable=density_var).grid(
            row=2, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Scale").grid(row=3, column=0, sticky="w")
        ttk.Entry(options, textvariable=scale_var).grid(
            row=3, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Include").grid(row=4, column=0, sticky="w")
        ttk.Entry(options, textvariable=include_var).grid(
            row=4, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Exclude").grid(row=5, column=0, sticky="w")
        ttk.Entry(options, textvariable=exclude_var).grid(
            row=5, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Dtype").grid(row=6, column=0, sticky="w")
        ttk.Combobox(
            options,
            textvariable=dtype_var,
            values=["", "float16", "bfloat16", "float32"],
            state="readonly",
        ).grid(row=6, column=1, sticky="ew", padx=6)
        ttk.Label(options, text="Output Dtype").grid(row=7, column=0, sticky="w")
        ttk.Combobox(
            options,
            textvariable=output_dtype_var,
            values=["", "float16", "bfloat16", "float32"],
            state="readonly",
        ).grid(row=7, column=1, sticky="ew", padx=6)
        ttk.Checkbutton(options, text="Normalize", variable=normalize_var).grid(
            row=8, column=0, sticky="w"
        )
        ttk.Checkbutton(options, text="Union", variable=union_var).grid(
            row=8, column=1, sticky="w"
        )
        options.columnconfigure(1, weight=1)
        actions = ttk.Frame(tab)
        actions.pack(fill=tk.X, padx=8, pady=6)
        ttk.Button(
            actions,
            text="Run",
            command=lambda: self._run(
                self._apply_cmd(
                    inputs,
                    base_var,
                    output_var,
                    method_var,
                    weights_var,
                    density_var,
                    include_var,
                    exclude_var,
                    dtype_var,
                    output_dtype_var,
                    scale_var,
                    normalize_var,
                    union_var,
                )
            ),
        ).pack(side=tk.LEFT, padx=4)
        return tab

    def _build_extract_tab(self, notebook: ttk.Notebook) -> ttk.Frame:
        tab = ttk.Frame(notebook)
        notebook.add(tab, text="Extract")
        base_var = tk.StringVar(value="")
        tuned_var = tk.StringVar(value="")
        output_var = tk.StringVar(value="")
        svd_rank_var = tk.StringVar(value="")
        include_var = tk.StringVar(value="")
        exclude_var = tk.StringVar(value="")
        self._path_row(tab, "Base", base_var, self._browse_open)
        self._path_row(tab, "Tuned", tuned_var, self._browse_open)
        self._path_row(tab, "Output", output_var, self._browse_save)
        options = ttk.Frame(tab)
        options.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(options, text="SVD Rank").grid(row=0, column=0, sticky="w")
        ttk.Entry(options, textvariable=svd_rank_var).grid(
            row=0, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Include").grid(row=1, column=0, sticky="w")
        ttk.Entry(options, textvariable=include_var).grid(
            row=1, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Exclude").grid(row=2, column=0, sticky="w")
        ttk.Entry(options, textvariable=exclude_var).grid(
            row=2, column=1, sticky="ew", padx=6
        )
        options.columnconfigure(1, weight=1)
        actions = ttk.Frame(tab)
        actions.pack(fill=tk.X, padx=8, pady=6)
        ttk.Button(
            actions,
            text="Run",
            command=lambda: self._run(
                self._extract_cmd(
                    base_var,
                    tuned_var,
                    output_var,
                    svd_rank_var,
                    include_var,
                    exclude_var,
                )
            ),
        ).pack(side=tk.LEFT, padx=4)
        return tab

    def _build_convert_tab(self, notebook: ttk.Notebook) -> ttk.Frame:
        tab = ttk.Frame(notebook)
        notebook.add(tab, text="Convert")
        input_var = tk.StringVar(value="")
        output_var = tk.StringVar(value="")
        preset_var = tk.StringVar(value="")
        add_prefix_var = tk.StringVar(value="")
        strip_prefix_var = tk.StringVar(value="")
        replace_var = tk.StringVar(value="")
        transpose_var = tk.StringVar(value="")
        rename_var = tk.BooleanVar(value=False)
        self._path_row(tab, "Input", input_var, self._browse_open)
        self._path_row(tab, "Output", output_var, self._browse_save)
        options = ttk.Frame(tab)
        options.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(options, text="Preset").grid(row=0, column=0, sticky="w")
        ttk.Combobox(
            options,
            textvariable=preset_var,
            values=["", "peft", "kohya", "diffusers"],
            state="readonly",
        ).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Label(options, text="Add Prefix").grid(row=1, column=0, sticky="w")
        ttk.Entry(options, textvariable=add_prefix_var).grid(
            row=1, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Strip Prefix").grid(row=2, column=0, sticky="w")
        ttk.Entry(options, textvariable=strip_prefix_var).grid(
            row=2, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Replace").grid(row=3, column=0, sticky="w")
        ttk.Entry(options, textvariable=replace_var).grid(
            row=3, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Transpose Regex").grid(row=4, column=0, sticky="w")
        ttk.Entry(options, textvariable=transpose_var).grid(
            row=4, column=1, sticky="ew", padx=6
        )
        ttk.Checkbutton(options, text="Rename LoRA", variable=rename_var).grid(
            row=5, column=0, sticky="w"
        )
        options.columnconfigure(1, weight=1)
        actions = ttk.Frame(tab)
        actions.pack(fill=tk.X, padx=8, pady=6)
        ttk.Button(
            actions,
            text="Run",
            command=lambda: self._run(
                self._convert_cmd(
                    input_var,
                    output_var,
                    preset_var,
                    add_prefix_var,
                    strip_prefix_var,
                    replace_var,
                    transpose_var,
                    rename_var,
                )
            ),
        ).pack(side=tk.LEFT, padx=4)
        return tab

    def _build_inspect_tab(self, notebook: ttk.Notebook) -> ttk.Frame:
        tab = ttk.Frame(notebook)
        notebook.add(tab, text="Inspect")
        input_var = tk.StringVar(value="")
        top_n_var = tk.StringVar(value="5")
        include_var = tk.StringVar(value="")
        exclude_var = tk.StringVar(value="")
        format_var = tk.StringVar(value="json")
        fast_var = tk.BooleanVar(value=True)
        timeout_var = tk.StringVar(value="30")
        self._path_row(tab, "Input", input_var, self._browse_open)
        options = ttk.Frame(tab)
        options.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(options, text="Top N").grid(row=0, column=0, sticky="w")
        ttk.Entry(options, textvariable=top_n_var).grid(
            row=0, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Include").grid(row=1, column=0, sticky="w")
        ttk.Entry(options, textvariable=include_var).grid(
            row=1, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Exclude").grid(row=2, column=0, sticky="w")
        ttk.Entry(options, textvariable=exclude_var).grid(
            row=2, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Format").grid(row=3, column=0, sticky="w")
        ttk.Combobox(
            options, textvariable=format_var, values=["json", "text"], state="readonly"
        ).grid(row=3, column=1, sticky="ew", padx=6)
        ttk.Checkbutton(options, text="Fast", variable=fast_var).grid(
            row=4, column=0, sticky="w"
        )
        ttk.Label(options, text="Timeout (s)").grid(row=4, column=1, sticky="w")
        ttk.Entry(options, textvariable=timeout_var).grid(
            row=4, column=2, sticky="ew", padx=6
        )
        options.columnconfigure(1, weight=1)
        options.columnconfigure(2, weight=1)
        actions = ttk.Frame(tab)
        actions.pack(fill=tk.X, padx=8, pady=6)
        ttk.Button(
            actions,
            text="Run",
            command=lambda: self._run(
                self._inspect_cmd(
                    input_var,
                    top_n_var,
                    include_var,
                    exclude_var,
                    format_var,
                    fast_var,
                    timeout_var,
                )
            ),
        ).pack(side=tk.LEFT, padx=4)
        return tab

    def _build_check_tab(self, notebook: ttk.Notebook) -> ttk.Frame:
        tab = ttk.Frame(notebook)
        notebook.add(tab, text="Check")
        inputs = InputListFrame(tab, "Inputs")
        inputs.pack(fill=tk.BOTH, expand=False, padx=8, pady=6)
        actions = ttk.Frame(tab)
        actions.pack(fill=tk.X, padx=8, pady=6)
        ttk.Button(
            actions,
            text="Run",
            command=lambda: self._run(self._check_cmd(inputs)),
        ).pack(side=tk.LEFT, padx=4)
        return tab

    def _build_search_tab(self, notebook: ttk.Notebook) -> ttk.Frame:
        tab = ttk.Frame(notebook)
        notebook.add(tab, text="Search")
        inputs = InputListFrame(tab, "Inputs")
        inputs.pack(fill=tk.BOTH, expand=False, padx=8, pady=6)
        grid_var = tk.StringVar(value="")
        samples_var = tk.StringVar(value="10")
        seed_var = tk.StringVar(value="42")
        scorer_var = tk.StringVar(value="")
        output_config_var = tk.StringVar(value="")
        options = ttk.Frame(tab)
        options.pack(fill=tk.X, padx=8, pady=6)
        ttk.Label(options, text="Grid").grid(row=0, column=0, sticky="w")
        ttk.Entry(options, textvariable=grid_var).grid(
            row=0, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Samples").grid(row=1, column=0, sticky="w")
        ttk.Entry(options, textvariable=samples_var).grid(
            row=1, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Seed").grid(row=2, column=0, sticky="w")
        ttk.Entry(options, textvariable=seed_var).grid(
            row=2, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Scorer").grid(row=3, column=0, sticky="w")
        ttk.Entry(options, textvariable=scorer_var).grid(
            row=3, column=1, sticky="ew", padx=6
        )
        ttk.Label(options, text="Output Config").grid(row=4, column=0, sticky="w")
        ttk.Entry(options, textvariable=output_config_var).grid(
            row=4, column=1, sticky="ew", padx=6
        )
        options.columnconfigure(1, weight=1)
        actions = ttk.Frame(tab)
        actions.pack(fill=tk.X, padx=8, pady=6)
        ttk.Button(
            actions,
            text="Run",
            command=lambda: self._run(
                self._search_cmd(
                    inputs,
                    grid_var,
                    samples_var,
                    seed_var,
                    scorer_var,
                    output_config_var,
                )
            ),
        ).pack(side=tk.LEFT, padx=4)
        return tab

    def _merge_cmd(
        self,
        inputs: InputListFrame,
        method_var: tk.StringVar,
        weights_var: tk.StringVar,
        density_var: tk.StringVar,
        svd_rank_var: tk.StringVar,
        include_var: tk.StringVar,
        exclude_var: tk.StringVar,
        dtype_var: tk.StringVar,
        output_dtype_var: tk.StringVar,
        output_var: tk.StringVar,
        normalize_var: tk.BooleanVar,
        union_var: tk.BooleanVar,
    ) -> list[str]:
        cmd = [*self._cli_prefix(), "merge", *inputs.values()]
        cmd.extend(["--output", output_var.get(), "--method", method_var.get()])
        self._append_arg(cmd, "--weights", weights_var.get())
        self._append_arg(cmd, "--density", density_var.get())
        self._append_arg(cmd, "--svd-rank", svd_rank_var.get())
        self._append_arg(cmd, "--include", include_var.get())
        self._append_arg(cmd, "--exclude", exclude_var.get())
        self._append_arg(cmd, "--dtype", dtype_var.get())
        self._append_arg(cmd, "--output-dtype", output_dtype_var.get())
        if normalize_var.get():
            cmd.append("--normalize")
        if union_var.get():
            cmd.append("--union")
        return cmd

    def _apply_cmd(
        self,
        inputs: InputListFrame,
        base_var: tk.StringVar,
        output_var: tk.StringVar,
        method_var: tk.StringVar,
        weights_var: tk.StringVar,
        density_var: tk.StringVar,
        include_var: tk.StringVar,
        exclude_var: tk.StringVar,
        dtype_var: tk.StringVar,
        output_dtype_var: tk.StringVar,
        scale_var: tk.StringVar,
        normalize_var: tk.BooleanVar,
        union_var: tk.BooleanVar,
    ) -> list[str]:
        cmd = [*self._cli_prefix(), "apply", *inputs.values()]
        cmd.extend(["--base", base_var.get(), "--output", output_var.get()])
        cmd.extend(["--method", method_var.get()])
        self._append_arg(cmd, "--weights", weights_var.get())
        self._append_arg(cmd, "--density", density_var.get())
        self._append_arg(cmd, "--include", include_var.get())
        self._append_arg(cmd, "--exclude", exclude_var.get())
        self._append_arg(cmd, "--dtype", dtype_var.get())
        self._append_arg(cmd, "--output-dtype", output_dtype_var.get())
        self._append_arg(cmd, "--scale", scale_var.get())
        if normalize_var.get():
            cmd.append("--normalize")
        if union_var.get():
            cmd.append("--union")
        return cmd

    def _extract_cmd(
        self,
        base_var: tk.StringVar,
        tuned_var: tk.StringVar,
        output_var: tk.StringVar,
        svd_rank_var: tk.StringVar,
        include_var: tk.StringVar,
        exclude_var: tk.StringVar,
    ) -> list[str]:
        cmd = [
            *self._cli_prefix(),
            "extract",
            "--base",
            base_var.get(),
            "--tuned",
            tuned_var.get(),
            "--output",
            output_var.get(),
        ]
        self._append_arg(cmd, "--svd-rank", svd_rank_var.get())
        self._append_arg(cmd, "--include", include_var.get())
        self._append_arg(cmd, "--exclude", exclude_var.get())
        return cmd

    def _convert_cmd(
        self,
        input_var: tk.StringVar,
        output_var: tk.StringVar,
        preset_var: tk.StringVar,
        add_prefix_var: tk.StringVar,
        strip_prefix_var: tk.StringVar,
        replace_var: tk.StringVar,
        transpose_var: tk.StringVar,
        rename_var: tk.BooleanVar,
    ) -> list[str]:
        cmd = [
            *self._cli_prefix(),
            "convert",
            "--input",
            input_var.get(),
            "--output",
            output_var.get(),
        ]
        self._append_arg(cmd, "--preset", preset_var.get())
        self._append_arg(cmd, "--add-prefix", add_prefix_var.get())
        self._append_arg(cmd, "--strip-prefix", strip_prefix_var.get())
        if replace_var.get():
            for item in replace_var.get().split(","):
                value = item.strip()
                if value:
                    cmd.extend(["--replace", value])
        self._append_arg(cmd, "--transpose", transpose_var.get())
        if rename_var.get():
            cmd.append("--rename-lora")
        return cmd

    def _inspect_cmd(
        self,
        input_var: tk.StringVar,
        top_n_var: tk.StringVar,
        include_var: tk.StringVar,
        exclude_var: tk.StringVar,
        format_var: tk.StringVar,
        fast_var: tk.BooleanVar,
        timeout_var: tk.StringVar,
    ) -> list[str]:
        cmd = [
            *self._cli_prefix(),
            "inspect",
            "--input",
            input_var.get(),
            "--top-n",
            top_n_var.get(),
            "--format",
            format_var.get(),
        ]
        if fast_var.get():
            cmd.append("--fast")
        self._append_arg(cmd, "--include", include_var.get())
        self._append_arg(cmd, "--exclude", exclude_var.get())
        self._append_arg(cmd, "--timeout", timeout_var.get())
        return cmd

    def _check_cmd(self, inputs: InputListFrame) -> list[str]:
        return [*self._cli_prefix(), "check", *inputs.values()]

    def _search_cmd(
        self,
        inputs: InputListFrame,
        grid_var: tk.StringVar,
        samples_var: tk.StringVar,
        seed_var: tk.StringVar,
        scorer_var: tk.StringVar,
        output_config_var: tk.StringVar,
    ) -> list[str]:
        cmd = [
            *self._cli_prefix(),
            "search",
            *inputs.values(),
        ]
        self._append_arg(cmd, "--grid", grid_var.get())
        self._append_arg(cmd, "--samples", samples_var.get())
        self._append_arg(cmd, "--seed", seed_var.get())
        self._append_arg(cmd, "--scorer", scorer_var.get())
        self._append_arg(cmd, "--output-config", output_config_var.get())
        return cmd

    def _path_row(
        self, parent: tk.Widget, label: str, var: tk.StringVar, handler
    ) -> None:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, padx=8, pady=4)
        ttk.Label(row, text=label, width=12).pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(row, text="Browse", command=lambda: handler(var)).pack(
            side=tk.LEFT, padx=4
        )

    def _browse_open(self, var: tk.StringVar) -> None:
        path = filedialog.askopenfilename(
            title="Select file",
            filetypes=[
                ("Model files", "*.safetensors *.pt *.bin"),
                ("All files", "*.*"),
            ],
        )
        if path:
            var.set(path)

    def _browse_save(self, var: tk.StringVar) -> None:
        path = filedialog.asksaveasfilename(
            title="Select output path",
            defaultextension=".safetensors",
            filetypes=[("safetensors", "*.safetensors"), ("All files", "*.*")],
        )
        if path:
            var.set(path)

    def _save_config(
        self,
        method_var: tk.StringVar,
        weights_var: tk.StringVar,
        density_var: tk.StringVar,
        svd_rank_var: tk.StringVar,
        include_var: tk.StringVar,
        exclude_var: tk.StringVar,
        dtype_var: tk.StringVar,
        output_dtype_var: tk.StringVar,
        normalize_var: tk.BooleanVar,
        union_var: tk.BooleanVar,
    ) -> None:
        path = filedialog.asksaveasfilename(
            title="Save config",
            defaultextension=".json",
            filetypes=[("json", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        data = {
            "method": method_var.get(),
            "weights": [float(w) for w in weights_var.get().split(",") if w.strip()],
            "density": float(density_var.get() or 0.2),
            "svd_rank": int(svd_rank_var.get()) if svd_rank_var.get() else None,
            "include": include_var.get().split(",") if include_var.get() else [],
            "exclude": exclude_var.get().split(",") if exclude_var.get() else [],
            "dtype": dtype_var.get() or None,
            "output_dtype": output_dtype_var.get() or None,
            "normalize": normalize_var.get(),
            "union": union_var.get(),
        }
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)

    def _load_config(
        self,
        method_var: tk.StringVar,
        weights_var: tk.StringVar,
        density_var: tk.StringVar,
        svd_rank_var: tk.StringVar,
        include_var: tk.StringVar,
        exclude_var: tk.StringVar,
        dtype_var: tk.StringVar,
        output_dtype_var: tk.StringVar,
        normalize_var: tk.BooleanVar,
        union_var: tk.BooleanVar,
    ) -> None:
        path = filedialog.askopenfilename(
            title="Load config",
            filetypes=[("json", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        method_var.set(data.get("method", method_var.get()))
        weights = data.get("weights", [])
        weights_var.set(",".join(str(w) for w in weights))
        density_var.set(str(data.get("density", density_var.get())))
        svd_rank = data.get("svd_rank")
        svd_rank_var.set("" if svd_rank is None else str(svd_rank))
        include_var.set(",".join(data.get("include", [])))
        exclude_var.set(",".join(data.get("exclude", [])))
        dtype_var.set(data.get("dtype") or "")
        output_dtype_var.set(data.get("output_dtype") or "")
        normalize_var.set(bool(data.get("normalize", False)))
        union_var.set(bool(data.get("union", False)))


def main() -> None:
    app = ToolkitGUI()
    app.mainloop()
