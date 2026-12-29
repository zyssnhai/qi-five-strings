"""Holdout. This module stays outside all public development imports."""
from math import tanh


def effect(position,before,action,centre,width,sign,size,state):
    t = (position-centre)/width
    inside = max(0.,1.-t*t)**2
    offset = sign*size*1.30*inside*state
    return position,offset,False,.53*state+.47*tanh(2.3*t)
