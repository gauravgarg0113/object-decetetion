import customtkinter as ctk
import PIL.Image as Image
import PIL.ImageTk as ImageTk
import asyncio
import websockets
import threading
import queue
import os
import time

WS_URI = "ws://127.0.0.1:8765"
IMAGE_DIR = os.path.join(os.path.dirname(__file__), "image")  # folder with images

def start_ws_listener(q: queue.Queue, uri: str):
    """Run asyncio websocket listener in a thread; push incoming predictions to q."""
    async def _listen():
        while True:
            try:
                async with websockets.connect(uri) as ws:
                    while True:
                        msg = await ws.recv()
                        if msg is None:
                            break
                        q.put(msg)
            except Exception:
                # reconnect on error after short sleep
                await asyncio.sleep(2)

    asyncio.run(_listen())

def find_image_for_label(label: str):
    """Try common image extensions for the given label name."""
    label_safe = label.strip()
    for ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp"):
        p = os.path.join(IMAGE_DIR, label_safe + ext)
        if os.path.exists(p):
            return p
    return None

def main():
    q = queue.Queue()

    # start websocket listener thread
    t = threading.Thread(target=start_ws_listener, args=(q, WS_URI), daemon=True)
    t.start()

    # build UI
    root = ctk.CTk()
    root.title("Object Classifier")
    root.geometry("500x600")

    title = ctk.CTkLabel(root, text="Object Classifier", font=ctk.CTkFont(size=20, weight="bold"))
    title.pack(pady=(12, 4))

    status_var = ctk.StringVar(value="Waiting for predictions...")
    status = ctk.CTkLabel(root, textvariable=status_var, wraplength=460, justify="center")
    status.pack(pady=6)

    img_frame = ctk.CTkFrame(root, width=440, height=440)
    img_frame.pack(pady=8)
    img_frame.pack_propagate(False)

    img_label = ctk.CTkLabel(img_frame, text="No image", corner_radius=8)
    img_label.pack(expand=True)

    # keep reference to PhotoImage to avoid GC
    img_label._photo = None

    def update_from_queue():
        try:
            while True:
                msg = q.get_nowait()
                # expected format "PRED:<label>" or other text
                if msg.startswith("PRED:"):
                    label = msg.split("PRED:", 1)[1].strip()
                    status_var.set(f"Something entered the room: {label}")
                    img_path = find_image_for_label(label)
                    if img_path:
                        try:
                            im = Image.open(img_path)
                            im.thumbnail((420, 420), Image.LANCZOS)
                            photo = ImageTk.PhotoImage(im)
                            img_label.configure(image=photo, text="")
                            img_label._photo = photo
                        except Exception:
                            img_label.configure(image=None, text=f"Image load error for {label}")
                            img_label._photo = None
                    else:
                        img_label.configure(image=None, text=f"No image for '{label}' (put {label}.png/.jpg in the image folder)")
                        img_label._photo = None
                else:
                    # show other server messages (errors etc.)
                    status_var.set(msg)
        except queue.Empty:
            pass
        root.after(100, update_from_queue)

    root.after(100, update_from_queue)
    root.mainloop()

if __name__ == "__main__":
    main()