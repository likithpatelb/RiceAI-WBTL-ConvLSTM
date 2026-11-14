import json
import os
import sys

def convert_py_to_ipynb(py_path, ipynb_path):
    if not os.path.exists(py_path):
        print(f"Error: {py_path} does not exist.")
        return
        
    with open(py_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    cells = []
    current_cell_type = None
    current_cell_source = []
    
    for line in lines:
        if line.startswith('# %% [markdown]'):
            # Save the previous cell
            if current_cell_type is not None:
                cells.append({
                    "cell_type": current_cell_type,
                    "metadata": {},
                    "source": current_cell_source
                })
            current_cell_type = "markdown"
            current_cell_source = []
        elif line.startswith('# %%'):
            # Save the previous cell
            if current_cell_type is not None:
                cells.append({
                    "cell_type": current_cell_type,
                    "metadata": {},
                    "source": current_cell_source
                })
            current_cell_type = "code"
            current_cell_source = []
        else:
            if current_cell_type == "markdown":
                # Strip leading '# ' or '#' from markdown cells
                if line.startswith('# '):
                    current_cell_source.append(line[2:])
                elif line.strip() == '#':
                    current_cell_source.append('\n')
                else:
                    current_cell_source.append(line)
            elif current_cell_type == "code":
                current_cell_source.append(line)
            else:
                # Before any cell block, ignore or treat as markdown/code.
                # Let's default to markdown if it's commented, otherwise code.
                pass
                
    # Save the final cell
    if current_cell_type is not None:
        cells.append({
            "cell_type": current_cell_type,
            "metadata": {},
            "source": current_cell_source
        })
        
    # Post-process to ensure outputs and execution counts are set for code cells
    # Module 5 intentionally wraps its complete pipeline in main().  A Python
    # function cannot span independent Jupyter code cells, so keep the whole
    # function body (including the final main() call) in one executable cell.
    if os.path.basename(py_path) == "Module5_WBTL_ConvLSTM_Seasonal_Training.py":
        main_index = next(
            (i for i, cell in enumerate(cells)
             if cell["cell_type"] == "code" and "def main():" in "".join(cell["source"])),
            None,
        )
        if main_index is not None:
            main_source = []
            for cell in cells[main_index:]:
                if cell["cell_type"] == "code":
                    main_source.extend(cell["source"])
            cells = cells[:main_index] + [{
                "cell_type": "code",
                "metadata": {},
                "source": main_source,
            }]

    for cell in cells:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    with open(ipynb_path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1)
    print(f"Successfully generated notebook: {ipynb_path}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        # Default behavior: run on all modules
        base_dir = os.path.dirname(os.path.abspath(__file__))
        modules = [
            ("Module2_Spatial_Image_Processing.py", "Module2_Spatial_Image_Processing.ipynb"),
            ("Module3_Integrated_Dataset.py", "Module3_Integrated_Dataset.ipynb"),
            ("Module4_SA_BSOA_Feature_Selection.py", "Module4_SA_BSOA_Feature_Selection.ipynb"),
            ("Module5_WBTL_ConvLSTM_Seasonal_Training.py", "Module5_WBTL_ConvLSTM_Seasonal_Training.ipynb")
        ]
        for py, ipynb in modules:
            convert_py_to_ipynb(os.path.join(base_dir, py), os.path.join(base_dir, ipynb))
    else:
        convert_py_to_ipynb(sys.argv[1], sys.argv[2])
