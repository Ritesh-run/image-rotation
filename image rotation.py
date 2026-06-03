import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, TextBox, Button
import tkinter as tk
from tkinter import filedialog
import os

# --- 1. VISUAL THEME ---
plt.style.use('dark_background')
COLOR_BG = '#121212'       
COLOR_PANEL = '#1E1E1E'    
COLOR_ACCENT = '#00E5FF'   
COLOR_TEXT = '#FFFFFF'     
COLOR_TITLE = '#FFC107'    
COLOR_MATH = '#76FF03'     

def rotate_image_high_quality(img_array, angle_degrees):
    """ Rotates image using Bilinear Interpolation. """
    height, width, channels = img_array.shape

    if angle_degrees == 0:
        return img_array, (1.0, 0.0)

    theta = np.radians(angle_degrees)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    
    # Backward Mapping Matrix
    rotation_matrix = np.array([[cos_t, sin_t], [-sin_t, cos_t]])

    # New Dimensions
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]])
    rotated_corners = np.dot(corners, rotation_matrix.T)
    min_x, min_y = np.min(rotated_corners, axis=0)
    max_x, max_y = np.max(rotated_corners, axis=0)

    new_width = int(np.ceil(max_x - min_x))
    new_height = int(np.ceil(max_y - min_y))

    # Coordinate Generation
    new_y, new_x = np.indices((new_height, new_width))
    new_coords = np.stack((new_x.flatten(), new_y.flatten()), axis=1)

    cx_new, cy_new = new_width / 2.0, new_height / 2.0
    cx_old, cy_old = width / 2.0, height / 2.0

    centered = new_coords - np.array([cx_new, cy_new])
    src_centered = np.dot(centered, rotation_matrix)
    src_coords = src_centered + np.array([cx_old, cy_old])

    x = src_coords[:, 0]
    y = src_coords[:, 1]

    x0 = np.floor(x).astype(int)
    x1 = x0 + 1
    y0 = np.floor(y).astype(int)
    y1 = y0 + 1

    valid_mask = (x0 >= 0) & (x1 < width) & (y0 >= 0) & (y1 < height)

    output_flat = np.zeros((new_height * new_width, channels), dtype=np.uint8)

    if np.any(valid_mask):
        x_v, y_v = x[valid_mask], y[valid_mask]
        x0_v, x1_v = x0[valid_mask], x1[valid_mask]
        y0_v, y1_v = y0[valid_mask], y1[valid_mask]

        wa = (x1_v - x_v) * (y1_v - y_v)
        wb = (x1_v - x_v) * (y_v - y0_v)
        wc = (x_v - x0_v) * (y1_v - y_v)
        wd = (x_v - x0_v) * (y_v - y0_v)

        wa = wa[:, None]; wb = wb[:, None]; wc = wc[:, None]; wd = wd[:, None]

        Ia = img_array[y0_v, x0_v]; Ib = img_array[y1_v, x0_v]
        Ic = img_array[y0_v, x1_v]; Id = img_array[y1_v, x1_v]

        pixel_values = (wa * Ia) + (wb * Ib) + (wc * Ic) + (wd * Id)
        output_flat[valid_mask] = pixel_values.astype(np.uint8)

    return output_flat.reshape((new_height, new_width, channels)), (cos_t, sin_t)

def main():
    root = tk.Tk(); root.withdraw()
    image_path = filedialog.askopenfilename(initialdir=os.getcwd(), title="Select Image", filetypes=[("Images", "*.jpg *.png *.jpeg")])
    if not image_path: return

    img_pil = Image.open(image_path)
    img_pil.thumbnail((400, 400)) 
    base_img = np.array(img_pil)
    orig_h, orig_w, _ = base_img.shape

    # --- UI SETUP ---
    fig = plt.figure(figsize=(16, 9)) # Standard Widescreen
    fig.patch.set_facecolor(COLOR_BG)
    fig.canvas.manager.set_window_title("Matrix Logic Viewer (Fixed Layout)")

    # --- LAYOUT FIX (SPACING) ---
    # Hum Coordinates aise set karenge: [Left, Bottom, Width, Height]
    # Images ko 'Bottom=0.45' par rakhenge (Upar shift kiya)
    # Slider ko 'Bottom=0.05' par rakhenge (Neeche shift kiya)
    # Beech mein 0.40 ka gap rahega taaki overlap na ho.

    # 1. Left Image Panel
    ax1 = plt.axes([0.05, 0.45, 0.25, 0.45]) 
    
    # 2. Center Logic Panel (Thoda choda kiya clear dikhne ke liye)
    ax_logic = plt.axes([0.33, 0.45, 0.34, 0.45]) 
    
    # 3. Right Image Panel
    ax2 = plt.axes([0.70, 0.45, 0.25, 0.45]) 

    # Images Setup
    ax1.imshow(base_img)
    ax1.set_title(f"INPUT ({orig_w}x{orig_h})", color=COLOR_TEXT, fontsize=10)
    ax1.axis('off')
    ax1.set_aspect('equal')

    displayed_img = ax2.imshow(base_img)
    ax2.set_title("OUTPUT", color=COLOR_ACCENT, fontsize=10)
    ax2.axis('off')
    ax2.set_aspect('equal')

    # Logic Panel Setup
    ax_logic.set_facecolor(COLOR_BG)
    ax_logic.set_xticks([]); ax_logic.set_yticks([])
    for spine in ax_logic.spines.values(): 
        spine.set_edgecolor(COLOR_ACCENT)
        spine.set_linewidth(1)

    ax_logic.text(0.5, 0.92, "LIVE MATRIX CALCULATION", color=COLOR_TITLE, 
                  ha='center', fontsize=12, fontweight='bold')
    
    logic_content = ax_logic.text(0.05, 0.85, "", color=COLOR_MATH, 
                                  fontsize=9.5, va='top', family='monospace') # Font thoda chota kiya fit hone ke liye

    # --- CONTROLS (MOVED DOWN) ---
    # Inhe Bottom=0.10 par set kiya hai taaki images se dur rahein
    
    # Slider
    ax_slider = plt.axes([0.20, 0.10, 0.40, 0.04], facecolor=COLOR_PANEL)
    slider = Slider(ax_slider, 'Angle ', 0, 360, valinit=0, color=COLOR_ACCENT)
    slider.label.set_color(COLOR_TEXT)
    slider.valtext.set_color(COLOR_ACCENT)

    # Text Box
    ax_box = plt.axes([0.65, 0.10, 0.10, 0.04])
    text_box = TextBox(ax_box, 'Val: ', initial="0", color=COLOR_PANEL, hovercolor='#333')
    text_box.label.set_color(COLOR_TEXT)
    text_box.text_disp.set_color(COLOR_ACCENT)

    # Reset Button
    ax_reset = plt.axes([0.80, 0.10, 0.10, 0.04])
    btn_reset = Button(ax_reset, 'Reset', color=COLOR_PANEL, hovercolor='#333')
    btn_reset.label.set_color(COLOR_ACCENT)

    # --- UPDATE LOGIC ---
    def update(val):
        try:
            if isinstance(val, str):
                angle = float(val)
                slider.eventson = False 
                slider.set_val(angle)
                slider.eventson = True
            else:
                angle = slider.val
                text_box.eventson = False
                text_box.set_val(f"{angle:.1f}")
                text_box.eventson = True

            rotated_img, (c, s) = rotate_image_high_quality(base_img, angle)
            
            displayed_img.set_data(rotated_img)
            h, w, _ = rotated_img.shape
            ax2.set_xlim(0, w); ax2.set_ylim(h, 0)

            # Matrix Logic
            px, py = orig_w, 0
            new_px = px * c - py * s
            new_py = px * s + py * c

            matrix_text = (
                f"Example: Rotating Top-Right Pixel\n"
                f"Original Pos (x,y): [{px}, {py}]\n\n"
                f"FORMULA:\n"
                f" [ Cos θ   -Sin θ ]   [ x ]   [ New x ]\n"
                f" [                ] x [   ] = [       ]\n"
                f" [ Sin θ    Cos θ ]   [ y ]   [ New y ]\n\n"
                f"CALCULATION (θ = {angle:.1f}°):\n"
                f" [ {c:5.2f}   {-s:5.2f} ]   [ {px:3} ]   [ {new_px:5.1f} ]\n"
                f" [                ] x [     ] = [       ]\n"
                f" [ {s:5.2f}    {c:5.2f} ]   [ {py:3} ]   [ {new_py:5.1f} ]\n\n"
                f"RESULT:\n"
                f"Pixel moved to ({int(new_px)}, {int(new_py)})"
            )
            logic_content.set_text(matrix_text)
            fig.canvas.draw_idle()

        except ValueError: pass

    def reset(event):
        slider.reset()
        text_box.set_val("0")

    slider.on_changed(update)
    text_box.on_submit(update)
    btn_reset.on_clicked(reset)
    
    update(0) 
    plt.show()

if __name__ == "__main__":
    main()