import warp as wp 
from const_params import *
from ccd import ee_collision_time, pt_collision_time
import abdtk 
@wp.kernel
def test_kernel(x: wp.array2d(dtype = vec3), toi: wp.array(dtype = scalar)):
    i = wp.tid()
    ea0 = x[i, 0]
    ea1 = x[i, 1]
    eb0 = x[i, 2]
    eb1 = x[i, 3]

    ea01 = x[i, 4]
    ea11 = x[i, 5]
    eb01 = x[i, 6]
    eb11 = x[i, 7]

    # t = ee_collision_time(ea0, ea1, eb0, eb1, 
                        #   ea01, ea11, eb01, eb11)
    t = pt_collision_time(ea0, ea1, eb0, eb1, 
                          ea01, ea11, eb01, eb11)
    toi[i] = t


class GeneratedStencil:
    case_name: str
    x0: np.ndarray
    velocity: np.ndarray
    expected_toi: float

def load_cases(case = ""):
    # Load and reconstruct
    loaded = np.load(f"../stencils{case}.npz")
    return (
        loaded['case_names'],
        loaded['x0_data'],
        loaded['velocity_data'],
        loaded['expected_toi'])

def test_ee():
    n_tests = 1000
    # xnp = np.random.rand(n_tests, 4, 3) * 10.0 - 5.0
    cn, x0_data, vel_data, toi_data = load_cases()
    x = wp.zeros((n_tests, 8), dtype = vec3)
    
    x0 = x0_data[: n_tests]
    x1 = x0 + vel_data[: n_tests]

    xnp = np.hstack((x0, x1))
    x.assign(xnp)
    
    toi = wp.zeros(n_tests, dtype = scalar)
    wp.launch(test_kernel, dim = n_tests, inputs = [x, toi])

    if n_tests <= 10:
        print(toi.numpy())
        print(toi_data[: n_tests])
    else: 
        tnp = toi.numpy()

        toi_abdtk = []
        for i in range(n_tests):

            t0 = xnp[i, :4]
            t1 = xnp[i, 4:8]

            # print(f" t0 shape = {t0.shape}, t1 shape = {t1.shape}")
            t = abdtk.ee_collision_time(t0[0].reshape((3, 1)), t0[1].reshape((3, 1)), t0[2].reshape((3, 1)), t0[3].reshape((3, 1)), t1[0].reshape((3, 1)), t1[1].reshape((3, 1)), t1[2].reshape((3, 1)), t1[3].reshape((3, 1)))
            toi_abdtk.append(t)
        
        toi_abdtk = np.array(toi_abdtk)

        toi_ref = toi_abdtk
        err = toi_ref - tnp
        print(f"Mean absolute error: {np.mean(np.abs(err)):.2e}, max absolute error: {np.max(np.abs(err)):.2e}")

        idx = np.where(np.abs(err) > 1e-3)
        print(f"problematic cases (abs error > 1e-3): {tnp[idx]}, expected: {toi_ref[idx]}, case names: {cn[idx]}")

def test_pt(): 
    n_tests = 1000
    # xnp = np.random.rand(n_tests, 4, 3) * 10.0 - 5.0
    cn, x0_data, vel_data, toi_data = load_cases("_pt")
    x = wp.zeros((n_tests, 8), dtype = vec3)
    
    x0 = x0_data[: n_tests]
    x1 = x0 + vel_data[: n_tests]

    xnp = np.hstack((x0, x1))
    x.assign(xnp)
    
    toi = wp.zeros(n_tests, dtype = scalar)
    wp.launch(test_kernel, dim = n_tests, inputs = [x, toi])

    if n_tests <= 10:
        print(toi.numpy())
        print(toi_data[: n_tests])
    else: 
        tnp = toi.numpy()

        toi_abdtk = []
        for i in range(n_tests):

            t0 = xnp[i, :4]
            t1 = xnp[i, 4:8]

            # print(f" t0 shape = {t0.shape}, t1 shape = {t1.shape}")
            t = abdtk.pt_collision_time(t0[0].reshape((3, 1)), t0[1].reshape((3, 1)), t0[2].reshape((3, 1)), t0[3].reshape((3, 1)), t1[0].reshape((3, 1)), t1[1].reshape((3, 1)), t1[2].reshape((3, 1)), t1[3].reshape((3, 1)))
            toi_abdtk.append(t)
        
        toi_abdtk = np.array(toi_abdtk)

        toi_ref = toi_abdtk
        err = toi_ref - tnp
        print(f"Mean absolute error: {np.mean(np.abs(err)):.2e}, max absolute error: {np.max(np.abs(err)):.2e}")

        idx = np.where(np.abs(err) > 1e-3)
        print(f"problematic cases (abs error > 1e-3): {tnp[idx]}, expected: {toi_ref[idx]}, case names: {cn[idx]}")

if __name__ == "__main__":
    wp.init()
    # test_ee()
    test_pt()

        

    
