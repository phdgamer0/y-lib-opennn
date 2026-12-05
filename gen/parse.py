#!/usr/bin/env python3
"""Read OpenNN's headers and write api.json: every class, its public constructors, methods and data members, the
namespace-level functions of chosen headers, and the enums. Only parsing; mapping to y-- types is in generate.py."""
import json, os, re, sys

SKIP_HEADERS = {"tinyxml2.h", "pch.h", "opennn.h", "registry.h", "formula_expression.h"}

def strip(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    # drop CUDA-only blocks: #ifdef OPENNN_CUDA ... #endif (with nesting), keep the #else part
    out, stack = [], []
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("#if"):
            cuda = "CUDA" in s or "__NVCC__" in s
            stack.append([cuda, False])
            continue
        if s.startswith("#else") and stack:
            stack[-1][1] = True
            continue
        if s.startswith("#endif") and stack:
            stack.pop()
            continue
        if s.startswith("#"):
            continue
        if any(c and not e for c, e in stack):
            continue
        out.append(line)
    return "\n".join(out)

def strip_bodies(text):
    """function bodies -> ';', keeping brace initializers such as `= {0}` or `({1, 2})`"""
    out, i = "", 0
    while i < len(text):
        if text[i] == "{":
            prev = out.rstrip()[-1:] if out.rstrip() else ""
            if prev in ("=", ",", "(", "{"):
                end = block(text, i + 1)
                out += "[" + text[i + 1:end - 1].replace(";", " ") + "]"  # brackets: no ';' inside, still balanced
                i = end
            else:
                i = block(text, i + 1); out += ";"
        else:
            out += text[i]; i += 1
    return out

def block(text, i):
    """text[i] is just after '{': return index just after the matching '}'"""
    depth = 1
    while depth and i < len(text):
        if text[i] == "{": depth += 1
        elif text[i] == "}": depth -= 1
        i += 1
    return i

def split_top(s, sep=","):
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<([{": depth += 1
        elif ch in ">)]}": depth -= 1
        if ch == sep and depth == 0:
            parts.append(cur); cur = ""
        else:
            cur += ch
    if cur.strip(): parts.append(cur)
    return [p.strip() for p in parts]

def norm(t):
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s*([<>,*&:])\s*", r"\1", t)
    return t.replace("std::", "").replace("Eigen::", "")

def parse_param(p):
    default = None
    if "=" in p:
        p, default = [x.strip() for x in p.split("=", 1)]
    m = re.match(r"^(.*?)([A-Za-z_]\w*)$", p)
    typ, name = p, ""
    if m and m.group(1).strip() and not m.group(1).strip().endswith(("::",)) and m.group(2) not in ("Index", "type", "string", "bool", "int", "float", "double", "size_t", "Shape", "MatrixR", "VectorR", "VectorI", "VectorB", "MatrixI"):
        last = m.group(1).rstrip()
        if last.endswith(("&", "*", ">")) or re.search(r"\w$", last):
            typ, name = last, m.group(2)
    return {"type": norm(typ), "name": name, "default": default}

NESTED = []  # (qualified name, kind, base, body) of types defined inside a class

def parse_decls(body, cls):
    """public declarations of a class body -> methods, ctors, fields"""
    # keep only public parts
    pieces, mode = [], "public" if cls["kind"] == "struct" else "private"
    i, start = 0, 0
    tokens = re.finditer(r"\b(public|private|protected)\s*:(?!:)", body)
    last = 0
    for t in tokens:
        if mode == "public": pieces.append(body[last:t.start()])
        mode = t.group(1); last = t.end()
    if mode == "public": pieces.append(body[last:])
    text = " ".join(pieces)
    # nested enums, classes and structs are taken out (enums are collected separately)
    while True:
        m = re.search(r"\b(enum(\s+class)?|struct|class)\s+(\w*)\s*(final\s*)?(:\s*(public\s+)?([\w:]+)[\w\s:]*)?\{", text)
        if not m: break
        end = block(text, m.end())
        if not m.group(1).startswith("enum") and m.group(3):
            NESTED.append((cls["name"] + "::" + m.group(3), m.group(1), m.group(7), text[m.end():end - 1], cls["header"]))
        # skip past a trailing ';'
        j = end
        while j < len(text) and text[j] in " \n\t": j += 1
        if j < len(text) and text[j] == ";": j += 1
        text = text[:m.start()] + " ; " + text[j:]
    out = strip_bodies(text)
    methods, ctors, fields = [], [], []
    for d in out.split(";"):
        d = re.sub(r"\s+", " ", d).strip()
        if not d or d.startswith(("using ", "friend ", "typedef ", "template", "static_assert", "explicit operator")): continue
        d = re.sub(r"^(virtual|inline|static|explicit|constexpr|FTXUI_EXPORT\(\w+\))\s+", "", d)
        d = re.sub(r"^(virtual|inline|static|explicit|constexpr)\s+", "", d)
        if "(" not in d or re.match(r"^[^(]*\w\s*=[^=]", d):  # a data member, perhaps with an initializer such as type(1)
            m = re.match(r"^(.*?)\s*([A-Za-z_]\w*)\s*(=.*)?$", d.split("=")[0].strip() if re.match(r"^[^(]*\w\s*=[^=]", d) else d)
            if m and m.group(1):
                fields.append({"type": norm(m.group(1)), "name": m.group(2)})
            continue
        m = re.match(r"^(.*?)\b(operator\s*\S+?|~?[A-Za-z_]\w*)\s*\((.*)\)\s*(const)?\s*(noexcept)?\s*(override|final)?\s*(=\s*(0|default|delete))?\s*$", d)
        if not m: continue
        ret, name, params, const, _, _, tail, kind = m.groups()
        ret = norm(ret or "")
        ps = [parse_param(p) for p in split_top(params)] if params.strip() and params.strip() != "void" else []
        if name == cls["name"]:
            if tail and "delete" in tail: continue
            ctors.append({"params": ps}); continue
        if name.startswith("~") or name.startswith("operator"): continue
        methods.append({"name": name, "ret": ret, "params": ps, "const": bool(const), "pure": bool(kind == "0")})
    return methods, ctors, fields

def main():
    src = sys.argv[1]
    api = {"classes": {}, "functions": {}, "enums": {}}
    for f in sorted(os.listdir(src)):
        if not f.endswith(".h") or f in SKIP_HEADERS: continue
        text = strip(open(os.path.join(src, f)).read())
        ns = re.search(r"namespace opennn\s*\{", text)
        if ns:
            text = text[ns.end():block(text, ns.end()) - 1]
        # enums anywhere: qualified by the class they are in when nested
        for m in re.finditer(r"\benum\s+(class\s+)?(\w+)\s*(:\s*\w+)?\s*\{([^}]*)\}", text):
            owner = None
            for c in re.finditer(r"\b(class|struct)\s+(\w+)[^;{]*\{", text[:m.start()]):
                if block(text, c.end()) > m.start(): owner = c.group(2)
            vals = [re.sub(r"\s*=.*", "", v).strip() for v in m.group(4).split(",") if v.strip()]
            api["enums"][(owner + "::" if owner else "") + m.group(2)] = vals
        # top-level classes
        i = 0
        top_spans = []
        while True:
            m = re.compile(r"\b(class|struct)\s+(?:OPENNN_API\s+)?(\w+)\s*(?:final\s*)?(?::\s*public\s+(\w+))?\s*\{").search(text, i)
            if not m: break
            end = block(text, m.end())
            cls = {"name": m.group(2), "kind": m.group(1), "base": m.group(3), "header": f}
            body = text[m.end():end - 1]
            cls["methods"], cls["ctors"], cls["fields"] = parse_decls(body, cls)
            cls["abstract"] = bool(re.search(r"\)\s*(const\s*)?(override\s*)?=\s*0\s*;", body))
            api["classes"][cls["name"]] = cls
            while NESTED:
                qn, kind, base, nbody, hdr = NESTED.pop(0)
                nc = {"name": qn, "kind": kind, "base": base, "header": hdr}
                nc["methods"], nc["ctors"], nc["fields"] = parse_decls(nbody, dict(nc, name=qn.split("::")[-1]))
                nc["abstract"] = bool(re.search(r"\)\s*(const\s*)?(override\s*)?=\s*0\s*;", nbody))
                api["classes"][qn] = nc
            top_spans.append((m.start(), end))
            i = end
        # namespace-level functions
        rest, last = "", 0
        for s, e in top_spans:
            rest += text[last:s] + ";"; last = e
        rest += text[last:]
        out = strip_bodies(rest)
        fns = []
        for d in out.split(";"):
            d = re.sub(r"\s+", " ", d).strip()
            if "(" not in d or d.startswith(("using", "template", "class", "struct", "enum", "namespace", "typedef")): continue
            d = re.sub(r"^(inline|static|extern|constexpr)\s+", "", d)
            m = re.match(r"^(.*?)\b([A-Za-z_]\w*)\s*\((.*)\)\s*$", d)
            if not m or not m.group(1).strip(): continue
            ps = [parse_param(p) for p in split_top(m.group(3))] if m.group(3).strip() and m.group(3).strip() != "void" else []
            fns.append({"name": m.group(2), "ret": norm(m.group(1)), "params": ps})
        if fns: api["functions"][f] = fns
    json.dump(api, open(sys.argv[2], "w"), indent=1)
    n = sum(len(c["methods"]) for c in api["classes"].values())
    print("%d classes, %d methods, %d constructors, %d free functions, %d enums" % (len(api["classes"]), n, sum(len(c["ctors"]) for c in api["classes"].values()), sum(len(v) for v in api["functions"].values()), len(api["enums"])))

if __name__ == "__main__":
    main()
