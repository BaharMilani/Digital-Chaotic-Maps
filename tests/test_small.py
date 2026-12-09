import unittest
import numpy as np
from maps import build_logistic, build_symmetric_tent, build_skew_tent
from graph import decompose

class SmallGraphTests(unittest.TestCase):
    def test_exact_orbits(self):
        for b in range(2, 7):
            M = 2**b
            for build in (lambda e: build_logistic(b,e), lambda e: build_symmetric_tent(b,e), lambda e: build_skew_tent(b,3*M//4,e)):
                F,G=build('sat'),build('wrap')
                h=int(np.flatnonzero(F!=G)[0])
                self.assertEqual(int(np.count_nonzero(F!=G)),1)
                periods=[]; reached=0
                for A in (F,G):
                    label,depth,lengths,basins=decompose(A)
                    self.assertEqual(int(sum(basins)),M)
                    pp=[]
                    for k in range(M):
                        seen={}; u=k
                        while u not in seen:
                            seen[u]=len(seen); u=int(A[u])
                        pp.append(len(seen)-seen[u])
                        self.assertEqual(pp[-1],lengths[label[k]])
                        self.assertEqual(seen[u],depth[k])
                        if A is F and h in seen: reached+=1
                    periods.append(sum(pp))
                self.assertEqual(periods[1]-periods[0],reached*(1-decompose(F)[2][decompose(F)[0][h]]))
                self.assertEqual(int(decompose(G)[3][decompose(G)[0][0]]),1+reached)
    def test_tent(self):
        for b in range(2,9):
            for endpoint in ('sat','wrap'):
                _,depth,lengths,basins=decompose(build_symmetric_tent(b,endpoint))
                self.assertEqual(max(lengths),b if endpoint=='sat' else 1)
                self.assertLessEqual(max(depth),b)
                self.assertEqual(max(basins),2**b-1 if endpoint=='sat' else 2**b)
