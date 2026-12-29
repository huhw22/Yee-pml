def cpml_storage(box):
    g = box._grid
    mem = sum(m.nbytes for d in box._memory.values() for _, m, *_ in d.strips)
    coeff = sum(v.nbytes for d in box._memory.values() for _, _, *coef in d.strips for v in coef)
    physical = box.E.nbytes + box.B.nbytes
    extended = g.e.nbytes + g.b.nbytes - physical
    scratch_bytes = g.scratch_j.nbytes + g.scratch_k.nbytes
    return {
        "physical_EB_bytes": physical,
        "boundary_EB_and_halo_bytes": extended,
        "mutable_auxiliary_recurrence_bytes": mem,
        "profile_coefficient_bytes": coeff,
        "scratch_bytes": scratch_bytes,
        "persistent_total_excluding_scratch_bytes": physical + extended + mem + coeff,
        "allocated_solver_arrays_total_bytes": physical + extended + mem + coeff + scratch_bytes,
    }
