from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
import math

app = FastAPI(title="Carhauling OR-Tools VRP Engine")

class LoadModel(BaseModel):
    id: int
    pickup_lat: float
    pickup_lon: float
    delivery_lat: float
    delivery_lon: float
    weight: float
    day_slot: int

class RouteRequest(BaseModel):
    loads: List[LoadModel]

TRAILER_CAPACITY = 25

def haversine(lat1, lon1, lat2, lon2):
    R = 3958.8
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

@app.post("/solve_vrp")
def solve_vrp(request: RouteRequest):
    ls = request.loads
    n = len(ls)
    if n < 2:
        return {"chain": []}
    
    # Coordinates mapping:
    # 0 = Depot (Pickup of the first load)
    # 1..n = Pickups
    # (n+1)..2n = Deliveries
    coords = [[ls[0].pickup_lat, ls[0].pickup_lon]]
    for ld in ls:
        coords.append([ld.pickup_lat, ld.pickup_lon])
    for ld in ls:
        coords.append([ld.delivery_lat, ld.delivery_lon])
        
    N = len(coords)
    
    # Internal distance matrix using fast haversine (multiplied by 10 for OR-tools integers)
    def dist(i, j):
        return int(haversine(coords[i][0], coords[i][1], coords[j][0], coords[j][1]) * 10)
        
    mgr = pywrapcp.RoutingIndexManager(N, 1, 0)
    mdl = pywrapcp.RoutingModel(mgr)
    
    dist_cb = mdl.RegisterTransitCallback(lambda fi, ti: dist(mgr.IndexToNode(fi), mgr.IndexToNode(ti)))
    mdl.SetArcCostEvaluatorOfAllVehicles(dist_cb)
    
    # Capacity Constraint: Max trailer weight <= 25
    def demand(fi):
        nd = mgr.IndexToNode(fi)
        if nd == 0: return 0
        if 1 <= nd <= n: return int(ls[nd-1].weight * 10)
        return -int(ls[nd-1-n].weight * 10)
        
    dcb = mdl.RegisterUnaryTransitCallback(demand)
    mdl.AddDimensionWithVehicleCapacity(dcb, 0, [int(TRAILER_CAPACITY * 10)], True, 'Cap')
    cap = mdl.GetDimensionOrDie('Cap')
    
    # Chronology (Ordered Days) Constraint
    order_cb = mdl.RegisterTransitCallback(lambda fi, ti: 1)
    max_slot = max(ld.day_slot for ld in ls) if ls else 0
    MAX_ORDER = (max_slot + 1) * 1000 + 2 * n
    mdl.AddDimension(order_cb, MAX_ORDER, MAX_ORDER, True, 'Order')
    order_dim = mdl.GetDimensionOrDie('Order')
    
    for i in range(n):
        pi = mgr.NodeToIndex(i + 1)
        di = mgr.NodeToIndex(i + 1 + n)
        slot = ls[i].day_slot
        
        # Chronology slots definition (0..999, 1000..1999, etc.)
        order_dim.CumulVar(pi).SetRange(slot * 1000, slot * 1000 + 999)
        
        # Pickup before Delivery rules
        mdl.AddPickupAndDelivery(pi, di)
        mdl.solver().Add(mdl.VehicleVar(pi) == mdl.VehicleVar(di))
        mdl.solver().Add(cap.CumulVar(pi) <= cap.CumulVar(di))
        mdl.solver().Add(order_dim.CumulVar(pi) <= order_dim.CumulVar(di))
        
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.seconds = max(3, min(25, n))
    
    sol = mdl.SolveWithParameters(params)
    if not sol:
        return {"chain": []}
        
    chain = []
    idx = mdl.Start(0)
    while not mdl.IsEnd(idx):
        nd = mgr.IndexToNode(idx)
        if len(coords[nd]) == 2:
            chain.append(coords[nd])
        idx = sol.Value(mdl.NextVar(idx))
        
    return {"chain": chain}

# Run via: uvicorn api_server:app --reload
