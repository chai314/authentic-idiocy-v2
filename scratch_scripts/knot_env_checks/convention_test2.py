import warnings, ast, collections; warnings.filterwarnings('ignore')
import numpy as np, sympy as sp, spherogram, regina, database_knotinfo as dk
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application, convert_xor
t,x=sp.symbols('t x'); TR=standard_transformations+(implicit_multiplication_application,convert_xor)
def P(s): return parse_expr(s.replace(' ',''),local_dict={'t':t,'x':x},transformations=TR)
K=[k for k in dk.link_list() if k['name'][:1].isdigit() and k['crossing_number'].isdigit() and 1<=int(k['crossing_number'])<=10]
c=collections.Counter(); ex=[]
for k in K:
    try: br=ast.literal_eval(k['braid_notation'])
    except Exception: c['nobraid']+=1; continue
    if not br or any(isinstance(a,list) for a in br): c['nobraid_or_nested']+=1; continue
    try:
        L=spherogram.Link(braid_closure=br)
    except Exception as e:
        c['build_fail']+=1; continue
    S=np.array(L.seifert_matrix(),dtype=float); f=int(round(np.sum(np.sign(np.linalg.eigvalsh(S+S.T)))))
    R=regina.Link.fromPD([tuple(y+1 for y in cc) for cc in L.PD_code()])
    jr=sp.expand(P(str(R.jones())).subs(x,sp.sqrt(t))); jk=P(k['jones_polynomial'])
    jr_ok = sp.expand(jr - jk)==0 or sp.expand(jr - t**sp.Integer(0)*jk)==0
    # allow t^k shift: compare normalized
    same_jones = sp.expand(jr-jk)==0
    sk=int(k['signature'])
    if same_jones:
        c['jones_equal']+=1
        if sk==0: c['sig0']+=1
        elif f==-sk: c['f==-sigK']+=1
        elif f==sk: c['f==sigK']+=1; ex.append((k['name'],f,sk))
        else: c['other']+=1
    else:
        c['jones_differ']+=1
print(dict(c)); print('f==sigK examples', ex[:10])
