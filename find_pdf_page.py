import os
import re
from difflib import SequenceMatcher
import cv2
import numpy as np
import fitz  # PyMuPDF
import concurrent.futures

PDF_RENDER_DPI = int(os.environ.get("PDF_FINDER_DPI", "120"))
MAX_WORKERS = max(1, int(os.environ.get("PDF_FINDER_MAX_WORKERS", "1")))
MAX_QUERY_IMAGE_DIM = max(300, int(os.environ.get("PDF_FINDER_MAX_QUERY_IMAGE_DIM", "1200")))
MAX_OCR_IMAGE_DIM = max(300, int(os.environ.get("PDF_FINDER_MAX_OCR_IMAGE_DIM", "650")))
MIN_OCR_IMAGE_DIM = max(240, int(os.environ.get("PDF_FINDER_MIN_OCR_IMAGE_DIM", "360")))
FUZZY_TEXT_THRESHOLD = float(os.environ.get("PDF_FINDER_FUZZY_THRESHOLD", "0.72"))
PARAGRAPH_TEXT_THRESHOLD = float(os.environ.get("PDF_FINDER_PARAGRAPH_THRESHOLD", "0.34"))
IMAGE_MIN_MATCHES = max(4, int(os.environ.get("PDF_FINDER_IMAGE_MIN_MATCHES", "6")))
IMAGE_RATIO_TEST = float(os.environ.get("PDF_FINDER_IMAGE_RATIO_TEST", "0.78"))
_easyocr_reader = None

cv2.setNumThreads(1)

def ensure_easyocr_bidi_compat():
    """
    EasyOCR imports get_display from the bidi package root, while some
    python-bidi versions expose it from bidi.algorithm only.
    """
    import bidi

    if not hasattr(bidi, "get_display"):
        from bidi.algorithm import get_display
        bidi.get_display = get_display

def get_easyocr_reader():
    global _easyocr_reader

    if _easyocr_reader is None:
        ensure_easyocr_bidi_compat()
        import easyocr
        try:
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        _easyocr_reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    return _easyocr_reader

def is_memory_error(error):
    message = str(error).lower()
    return (
        "not enough memory" in message
        or "defaultcpuallocator" in message
        or "paging file is too small" in message
        or "bad allocation" in message
        or "out of memory" in message
    )

def pixmap_to_cv2(pix):
    img_data = pix.tobytes("png")
    nparr = np.frombuffer(img_data, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)

def pixmap_to_cv2_color(pix):
    img_data = pix.tobytes("png")
    nparr = np.frombuffer(img_data, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)

def resize_to_max_dimension(image, max_dimension):
    height, width = image.shape[:2]
    current_max = max(width, height)
    if current_max <= max_dimension:
        return image

    scale = max_dimension / current_max
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)

def read_query_image_text(query_img_path):
    """
    OCR only needs enough pixels to read the query text. Downscaling before
    EasyOCR avoids large CPU tensor allocations on high-resolution uploads.
    """
    reader = get_easyocr_reader()
    image = cv2.imread(query_img_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return ""

    ocr_dimensions = []
    for max_dimension in (MAX_OCR_IMAGE_DIM, 520, MIN_OCR_IMAGE_DIM):
        if max_dimension not in ocr_dimensions:
            ocr_dimensions.append(max_dimension)

    last_memory_error = None
    for max_dimension in ocr_dimensions:
        ocr_image = resize_to_max_dimension(image, max_dimension)
        try:
            result = reader.readtext(
                ocr_image,
                detail=0,
                batch_size=1,
                workers=0,
                canvas_size=max_dimension,
                mag_ratio=1.0,
                decoder="greedy",
            )
            return " ".join(result).strip()
        except (RuntimeError, MemoryError) as error:
            if not is_memory_error(error):
                raise
            last_memory_error = error

    raise RuntimeError(
        "OCR needs more memory than Windows currently has available. "
        "Close other apps or increase the Windows paging file, then try a smaller cropped image."
    ) from last_memory_error

def normalize_text(value):
    return re.sub(r"\s+", " ", value or "").strip()

def normalize_for_match(value):
    value = normalize_text(value).lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return normalize_text(value)

def text_search_candidates(query_text):
    query = normalize_text(query_text)
    words = query.split()
    candidates = []

    if query:
        candidates.append(query)

    min_window_size = 4 if len(words) >= 6 else 2
    for window_size in range(min(10, len(words)), min_window_size - 1, -1):
        for start in range(0, len(words) - window_size + 1):
            candidate = " ".join(words[start:start + window_size])
            candidates.append(candidate)

    if len(words) <= 5:
        for word in words:
            clean_word = re.sub(r"[^A-Za-z0-9]", "", word)
            if len(clean_word) >= 4:
                candidates.append(clean_word)

    unique_candidates = []
    seen = set()
    for candidate in candidates:
        key = normalize_for_match(candidate)
        if key and key not in seen:
            seen.add(key)
            unique_candidates.append(candidate)

    return unique_candidates

def find_text_instances(page, query_text):
    for candidate in text_search_candidates(query_text):
        instances = page.search_for(candidate)
        if instances:
            return instances, candidate, 100

    page_text = normalize_for_match(page.get_text("text"))
    query = normalize_for_match(query_text)
    if query and query in page_text:
        return [], query_text, 95

    return [], "", 0

STOPWORDS = {
    "the", "and", "for", "are", "with", "that", "this", "from", "was", "were",
    "have", "has", "had", "into", "such", "their", "there", "which", "will",
    "can", "shall", "may", "also", "its", "his", "her", "our", "your", "you",
    "about", "when", "where", "what", "why", "how", "is", "am", "to", "of",
    "in", "on", "at", "by", "as", "or", "an", "a"
}

def meaningful_words(value):
    return {
        word for word in normalize_for_match(value).split()
        if len(word) >= 3 and word not in STOPWORDS
    }

def paragraph_score(query_text, paragraph_text):
    query_words = meaningful_words(query_text)
    paragraph_words = meaningful_words(paragraph_text)

    if not query_words or not paragraph_words:
        return 0

    query_norm = normalize_for_match(query_text)
    paragraph_norm = normalize_for_match(paragraph_text)
    if query_norm and query_norm in paragraph_norm:
        return 1

    common_words = len(query_words & paragraph_words)
    query_coverage = common_words / len(query_words)
    paragraph_coverage = common_words / len(paragraph_words)
    sequence_score = fuzzy_score(query_norm, paragraph_norm)
    coverage = max(query_coverage, paragraph_coverage)
    return (coverage * 0.82) + (sequence_score * 0.18)

def find_paragraph_page_match(page, query_text):
    best_score = 0
    best_text = ""
    blocks = page.get_text("blocks")

    for block in blocks:
        paragraph = normalize_text(block[4] if len(block) > 4 else "")
        if not paragraph:
            continue

        score = paragraph_score(query_text, paragraph)
        if score > best_score:
            best_score = score
            best_text = paragraph

    full_text = normalize_text(page.get_text("text"))
    if full_text:
        score = paragraph_score(query_text, full_text)
        if score > best_score:
            best_score = score
            best_text = full_text

    if best_score < PARAGRAPH_TEXT_THRESHOLD:
        return None

    return {
        "score": best_score,
        "text": best_text
    }

def draw_text_instances(page_img_color, text_instances):
    if page_img_color is None or not text_instances:
        return

    scale = PDF_RENDER_DPI / 72
    for inst in text_instances:
        x0, y0 = inst.x0 * scale, inst.y0 * scale
        x1, y1 = inst.x1 * scale, inst.y1 * scale
        cv2.rectangle(page_img_color, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 0), 3)

def fuzzy_score(left, right):
    return SequenceMatcher(None, left.lower(), right.lower()).ratio()

def find_fuzzy_page_match(page, query_text):
    query = normalize_text(query_text)
    if not query:
        return None

    best_score = 0
    best_text = ""
    blocks = page.get_text("blocks")

    for block in blocks:
        block_text = normalize_text(block[4] if len(block) > 4 else "")
        if not block_text:
            continue

        score = fuzzy_score(query, block_text)
        if score > best_score:
            best_score = score
            best_text = block_text

        words = block_text.split()
        query_word_count = max(3, len(query.split()))
        for window_size in range(max(3, query_word_count - 2), query_word_count + 3):
            if window_size > len(words):
                continue
            for start in range(0, len(words) - window_size + 1):
                candidate = " ".join(words[start:start + window_size])
                score = fuzzy_score(query, candidate)
                if score > best_score:
                    best_score = score
                    best_text = candidate

    if best_score < FUZZY_TEXT_THRESHOLD:
        return None

    return {
        "score": best_score,
        "text": best_text
    }

def get_matching_paragraph(page, query_text):
    """
    Return the text block that contains the query, falling back to a short
    context window when the PDF stores text in unusual block boundaries.
    """
    query = normalize_text(query_text).lower()
    blocks = page.get_text("blocks")

    for block in blocks:
        paragraph = normalize_text(block[4] if len(block) > 4 else "")
        if query and query in paragraph.lower():
            return paragraph

    full_text = normalize_text(page.get_text("text"))
    lower_text = full_text.lower()
    index = lower_text.find(query)
    if index == -1:
        return ""

    start = max(0, index - 180)
    end = min(len(full_text), index + len(query) + 180)
    return full_text[start:end].strip()

def get_fuzzy_paragraph(page, fuzzy_match):
    if not fuzzy_match:
        return ""

    fuzzy_text = normalize_text(fuzzy_match.get("text", ""))
    if not fuzzy_text:
        return ""

    paragraph = get_matching_paragraph(page, fuzzy_text)
    if paragraph:
        return paragraph

    return fuzzy_text

def create_page_outputs(doc, page_index, pdf_name, result_image_name):
    page = doc[page_index]
    pix = page.get_pixmap(dpi=PDF_RENDER_DPI)
    page_img_color = pixmap_to_cv2_color(pix)

    os.makedirs("temp_pages", exist_ok=True)
    result_path = os.path.join("temp_pages", result_image_name)
    success, encoded_img = cv2.imencode(".png", page_img_color)
    if success:
        with open(result_path, "wb") as f:
            f.write(encoded_img.tobytes())
    else:
        result_path = None

    result_pdf_path = os.path.join("temp_pages", f"page_{page_index + 1}_of_{pdf_name}")
    try:
        new_doc = fitz.open()
        new_doc.insert_pdf(doc, from_page=page_index, to_page=page_index)
        new_doc.save(result_pdf_path)
        new_doc.close()
    except Exception as e:
        print("Error creating download PDF:", e)
        result_pdf_path = None

    return result_path, result_pdf_path, page_img_color

def find_pdf_text_page(search_text, pdf_paths, result_image_name="result_match.png"):
    if not isinstance(pdf_paths, list):
        pdf_paths = [pdf_paths]

    search_text = normalize_text(search_text)
    if not search_text:
        return (None, None, 0, None, None)

    best_paragraph_match = None

    for pdf_path in pdf_paths:
        pdf_name = os.path.basename(pdf_path)

        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            print(f"Error opening {pdf_name}: {e}")
            continue

        try:
            for i in range(len(doc)):
                page = doc[i]
                paragraph_match = find_paragraph_page_match(page, search_text)
                if paragraph_match and (
                    best_paragraph_match is None or paragraph_match["score"] > best_paragraph_match["score"]
                ):
                    best_paragraph_match = {
                        "score": paragraph_match["score"],
                        "text": paragraph_match["text"],
                        "pdf_name": pdf_name,
                        "page_num": i + 1,
                        "pdf_path": pdf_path,
                        "page_index": i,
                    }

                text_instances, matched_text, exact_score = find_text_instances(page, search_text)

                if not text_instances:
                    if exact_score:
                        try:
                            result_path, result_pdf_path, _ = create_page_outputs(
                                doc, i, pdf_name, result_image_name
                            )
                        except Exception as e:
                            print("Error creating normalized text result:", e)
                            result_path = None
                            result_pdf_path = None

                        paragraph = paragraph_match["text"] if paragraph_match else get_matching_paragraph(page, search_text)
                        return (pdf_name, i + 1, exact_score, result_path, result_pdf_path, paragraph)
                    else:
                        fuzzy_match = find_fuzzy_page_match(page, search_text)
                        if fuzzy_match and (
                            best_paragraph_match is None or fuzzy_match["score"] > best_paragraph_match["score"]
                        ):
                            best_paragraph_match = {
                                "score": fuzzy_match["score"],
                                "text": fuzzy_match["text"],
                                "pdf_name": pdf_name,
                                "page_num": i + 1,
                                "pdf_path": pdf_path,
                                "page_index": i,
                            }
                    continue

                result_path, result_pdf_path, page_img_color = create_page_outputs(
                    doc, i, pdf_name, result_image_name
                )

                draw_text_instances(page_img_color, text_instances)
                success, encoded_img = cv2.imencode(".png", page_img_color)
                if success and result_path:
                    with open(result_path, "wb") as f:
                        f.write(encoded_img.tobytes())

                paragraph = paragraph_match["text"] if paragraph_match else get_matching_paragraph(page, matched_text)
                return (pdf_name, i + 1, max(len(text_instances), exact_score), result_path, result_pdf_path, paragraph)
        finally:
            if not doc.is_closed:
                doc.close()

    if best_paragraph_match is not None:
        try:
            doc = fitz.open(best_paragraph_match["pdf_path"])
            result_path, result_pdf_path, _ = create_page_outputs(
                doc,
                best_paragraph_match["page_index"],
                best_paragraph_match["pdf_name"],
                result_image_name
            )
            doc.close()
        except Exception as e:
            print("Error creating fuzzy result:", e)
            result_path = None
            result_pdf_path = None

        return (
            best_paragraph_match["pdf_name"],
            best_paragraph_match["page_num"],
            int(best_paragraph_match["score"] * 100),
            result_path,
            result_pdf_path,
            best_paragraph_match["text"]
        )

    return (None, None, 0, None, None, None)

def process_single_pdf(args):
    """
    Worker function to process a single PDF.
    Returns: (pdf_name, best_page, max_good_matches, final_image_bytes)
    """
    pdf_path, query_img_path, search_mode = args
    pdf_name = os.path.basename(pdf_path)
    
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"Error opening {pdf_name}: {e}")
        return (None, None, 0, None)

    best_match_page = None
    max_good_matches = 0
    final_image_bytes = None

    if search_mode == "IMAGE":
        query_img = cv2.imread(query_img_path, cv2.IMREAD_GRAYSCALE)
        if query_img is None: return (None, None, 0, None)
        query_img = resize_to_max_dimension(query_img, MAX_QUERY_IMAGE_DIM)
            
        sift = cv2.SIFT_create()
        kp1, des1 = sift.detectAndCompute(query_img, None)
        
        if des1 is None or len(des1) < 2: return (None, None, 0, None)

        index_params = dict(algorithm=1, trees=5)
        search_params = dict(checks=50)
        flann = cv2.FlannBasedMatcher(index_params, search_params)

        best_kp1 = None
        best_kp2 = None
        best_good_matches = []
        best_pixmap = None

        for i in range(len(doc)):
            try:
                page_num = i + 1
                pix = doc[i].get_pixmap(dpi=PDF_RENDER_DPI)
                page_img = pixmap_to_cv2(pix)
                
                if page_img is None: continue
                    
                kp2, des2 = sift.detectAndCompute(page_img, None)
                if des2 is None or len(des2) < 2: continue

                matches = flann.knnMatch(des1, des2, k=2)
                good_matches = [m for m, n in matches if m.distance < IMAGE_RATIO_TEST * n.distance]
                
                num_good_matches = len(good_matches)
                if num_good_matches > max_good_matches:
                    max_good_matches = num_good_matches
                    best_match_page = page_num
                    best_good_matches = good_matches
                    best_kp1 = kp1
                    best_kp2 = kp2
                    best_pixmap = pix
            except Exception:
                continue

        if max_good_matches >= IMAGE_MIN_MATCHES and best_match_page is not None:
            # Draw bounding box here in the worker to avoid pickling keypoints
            try:
                page_img_color = pixmap_to_cv2_color(best_pixmap)
                src_pts = np.float32([ best_kp1[m.queryIdx].pt for m in best_good_matches ]).reshape(-1,1,2)
                dst_pts = np.float32([ best_kp2[m.trainIdx].pt for m in best_good_matches ]).reshape(-1,1,2)
                
                M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
                if M is not None:
                    h, w = query_img.shape
                    pts = np.float32([ [0,0],[0,h-1],[w-1,h-1],[w-1,0] ]).reshape(-1,1,2)
                    dst = cv2.perspectiveTransform(pts, M)
                    page_img_color = cv2.polylines(page_img_color, [np.int32(dst)], True, (0, 255, 0), 3, cv2.LINE_AA)
                
                # Encode final image to bytes
                success, encoded_img = cv2.imencode('.png', page_img_color)
                if success:
                    final_image_bytes = encoded_img.tobytes()
            except Exception as e:
                print(f"Error drawing bounding box: {e}")

    elif search_mode == "TEXT":
        search_text = read_query_image_text(query_img_path)
        
        if not search_text: return (None, None, 0, None)
        
        words = search_text.split()
        if not words: return (None, None, 0, None)
        
        # Searching PDF text
        search_word = words[0]
        if len(words) > 1 and len(words[0]) < 4:
             search_word = " ".join(words[:2])

        for i in range(len(doc)):
            page = doc[i]
            text_instances = page.search_for(search_word)
            if text_instances:
                best_match_page = i + 1
                max_good_matches = 100
                
                pix = page.get_pixmap(dpi=PDF_RENDER_DPI)
                page_img_color = pixmap_to_cv2_color(pix)
                
                scale = PDF_RENDER_DPI / 72
                for inst in text_instances:
                    x0, y0, x1, y1 = inst.x0 * scale, inst.y0 * scale, inst.x1 * scale, inst.y1 * scale
                    cv2.rectangle(page_img_color, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 0), 3)
                
                success, encoded_img = cv2.imencode('.png', page_img_color)
                if success:
                    final_image_bytes = encoded_img.tobytes()
                break
                
    doc.close()
    return (pdf_name, best_match_page, max_good_matches, final_image_bytes)

def find_similar_pdf_page(query_image_path, pdf_paths, search_mode="IMAGE"):
    """
    Search multiple PDFs. Image matching uses a small worker pool to avoid
    overloading the machine. OCR text is read once, then searched normally.
    """
    if not isinstance(pdf_paths, list):
        pdf_paths = [pdf_paths]

    if search_mode == "TEXT":
        search_text = read_query_image_text(query_image_path)

        if not search_text:
            return (None, None, 0, None, None)

        return find_pdf_text_page(search_text, pdf_paths)

    overall_best_pdf = None
    overall_best_match_page = None
    overall_max_good_matches = 0
    best_img_bytes = None

    args_list = [(path, query_image_path, search_mode) for path in pdf_paths]

    worker_count = min(MAX_WORKERS, len(args_list))
    if worker_count == 1:
        results = map(process_single_pdf, args_list)
    else:
        executor = concurrent.futures.ProcessPoolExecutor(max_workers=worker_count)
        results = executor.map(process_single_pdf, args_list)

    try:
        for result in results:
            pdf_name, page_num, matches, img_bytes = result
            if pdf_name and matches > overall_max_good_matches:
                overall_max_good_matches = matches
                overall_best_pdf = pdf_name
                overall_best_match_page = page_num
                best_img_bytes = img_bytes
    finally:
        if worker_count > 1:
            executor.shutdown()

    MIN_MATCH = IMAGE_MIN_MATCHES if search_mode == "IMAGE" else 1

    if overall_best_pdf is not None and overall_max_good_matches >= MIN_MATCH:
        result_path = None
        result_pdf_path = None
        if best_img_bytes:
            os.makedirs("temp_pages", exist_ok=True)
            result_path = os.path.join("temp_pages", "result_match.png")
            with open(result_path, "wb") as f:
                f.write(best_img_bytes)
                
            for path in pdf_paths:
                if os.path.basename(path) == overall_best_pdf:
                    try:
                        doc = fitz.open(path)
                        new_doc = fitz.open()
                        new_doc.insert_pdf(doc, from_page=overall_best_match_page-1, to_page=overall_best_match_page-1)
                        result_pdf_path = os.path.join("temp_pages", f"page_{overall_best_match_page}_of_{overall_best_pdf}")
                        new_doc.save(result_pdf_path)
                        new_doc.close()
                        doc.close()
                    except Exception as e:
                        print("Error creating download PDF:", e)
                    break
                
        return (overall_best_pdf, overall_best_match_page, overall_max_good_matches, result_path, result_pdf_path)

    return (None, None, 0, None, None)

def find_typed_text_pdf_page(query_text, pdf_paths):
    """
    Search selectable PDF text from typed input.
    Returns: (pdf_name, page_num, match_count, result_image_path, result_pdf_path, paragraph)
    """
    if not isinstance(pdf_paths, list):
        pdf_paths = [pdf_paths]

    search_text = normalize_text(query_text)
    if not search_text:
        return (None, None, 0, None, None, None)

    best_match = None

    for pdf_path in pdf_paths:
        pdf_name = os.path.basename(pdf_path)

        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            print(f"Error opening {pdf_name}: {e}")
            continue

        try:
            for i in range(len(doc)):
                page = doc[i]
                paragraph_match = find_paragraph_page_match(page, search_text)
                if not paragraph_match:
                    continue

                if best_match is None or paragraph_match["score"] > best_match["score"]:
                    best_match = {
                        "score": paragraph_match["score"],
                        "text": paragraph_match["text"],
                        "pdf_name": pdf_name,
                        "page_num": i + 1,
                        "pdf_path": pdf_path,
                        "page_index": i,
                    }
        finally:
            if not doc.is_closed:
                doc.close()

    if best_match is not None:
        try:
            doc = fitz.open(best_match["pdf_path"])
            page = doc[best_match["page_index"]]
            text_instances, matched_text, exact_score = find_text_instances(page, search_text)
            result_path, result_pdf_path, page_img_color = create_page_outputs(
                doc,
                best_match["page_index"],
                best_match["pdf_name"],
                "typed_text_match.png"
            )
            draw_text_instances(page_img_color, text_instances)
            success, encoded_img = cv2.imencode(".png", page_img_color)
            if success and result_path:
                with open(result_path, "wb") as f:
                    f.write(encoded_img.tobytes())
            doc.close()
        except Exception as e:
            print("Error creating typed text result:", e)
            result_path = None
            result_pdf_path = None

        return (
            best_match["pdf_name"],
            best_match["page_num"],
            int(best_match["score"] * 100),
            result_path,
            result_pdf_path,
            best_match["text"]
        )

    return (None, None, 0, None, None, None)
