"""Task allocators used by the evaluation harness.

OptimizationBased: HungarianAllocator (assignment), wps_bound (exact MILP bound, conservative
replay model and rolling-horizon routing model).
MarketBased: CBBA, CBBA_Replan (incl. time-extended CBBA-L), PerformanceImpact.
Heuristic: urgency_pair (hand-designed edge cost shaping).
"""
