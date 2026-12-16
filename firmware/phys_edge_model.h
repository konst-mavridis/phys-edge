#ifndef PHYS_EDGE_MODEL_H
#define PHYS_EDGE_MODEL_H

/* Resolve standard headers portably, including toolchains with a restricted
 * include search path.  The fallbacks keep the header usable in both C and C++. */
#if defined(__has_include)
#  if __has_include(<math.h>)
#    include <math.h>
#    define PHYS_HAVE_MATH_H 1
#  endif
#  if __has_include(<stdint.h>)
#    include <stdint.h>
#    define PHYS_HAVE_STDINT_H 1
#  endif
#  if __has_include(<stdbool.h>)
#    include <stdbool.h>
#    define PHYS_HAVE_STDBOOL_H 1
#  endif
#else
#  include <math.h>
#  include <stdint.h>
#  include <stdbool.h>
#  define PHYS_HAVE_MATH_H 1
#  define PHYS_HAVE_STDINT_H 1
#  define PHYS_HAVE_STDBOOL_H 1
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifndef PHYS_HAVE_STDINT_H
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
#endif

#ifndef PHYS_HAVE_STDBOOL_H
#ifdef __cplusplus
/* bool, true, and false are built-in in C++. */
#else
typedef _Bool bool;
#define true 1
#define false 0
#endif
#endif

#ifndef PHYS_HAVE_MATH_H
extern float sinf(float);
extern float expf(float);
extern float log1pf(float);
extern float powf(float, float);
extern float tanhf(float);
extern float fabsf(float);
#endif

// --- 1. Learned Physical Parameters ---
#define PHYS_Z 1.91735840e+02f
#define PHYS_K_D 9.42666292e-01f
#define PHYS_P_EXP 3.35740447e+00f
#define PHYS_THETA_R 1.95140183e-01f
#define PHYS_THETA_FC 4.82178658e-01f
#define PHYS_A0 9.77003098e+00f
#define PHYS_A1 1.57100286e+01f
#define PHYS_A2 2.87642689e+01f
#define PHYS_IRR_DECAY 7.00000000e-01f
#define PHYS_HORIZON 12

// --- 2. Residual MLP Weights & Biases (6 -> 24 -> 24 -> 1) ---
static const float MLP_W0[144] = { 2.61174947e-01f, 1.96733320e+00f, -5.02921224e-01f, 3.34559172e-01f, -9.88521352e-02f, 1.48801459e-02f, -1.45932689e-01f, 3.88941228e-01f, 1.18487096e+00f, -2.86374897e-01f, 4.28579701e-03f, 1.36205658e-01f, 2.47346014e-01f, -2.11400938e+00f, 6.10423803e-01f, -1.57005683e-01f, 1.96190521e-01f, -3.58513892e-02f, -3.74986768e-01f, -8.81553948e-01f, -9.10845637e-01f, -2.37002105e-01f, -3.01816668e-02f, 1.08781219e-01f, -5.21337271e-01f, -6.96970940e-01f, -1.47677553e+00f, -2.30331585e-01f, -2.93080583e-02f, 4.47076038e-02f, 4.22183573e-01f, -2.18208408e+00f, 1.00556612e+00f, 7.65412450e-02f, -8.03143010e-02f, 2.76068836e-01f, -8.69325362e-03f, 2.04271841e+00f, -6.72193050e-01f, -1.45589486e-01f, 4.76769656e-02f, -4.33467664e-02f, 2.30096728e-01f, 1.84566760e+00f, -3.71608675e-01f, -1.06096752e-01f, 2.17185438e-01f, 4.29258868e-03f, 2.34884068e-01f, 2.42120242e+00f, -1.12604821e+00f, -1.24315374e-01f, -2.59767830e-01f, 2.41937593e-01f, 2.20033601e-01f, 1.27900362e+00f, 4.17978406e-01f, 9.92124453e-02f, 2.74333477e-01f, -3.16510290e-01f, -4.98820283e-03f, -2.23196077e+00f, 6.43934548e-01f, -1.95576519e-01f, 5.51389530e-02f, -1.30863087e-02f, 4.61088806e-01f, -1.24901271e+00f, -8.76969099e-02f, -1.73403919e-01f, 2.90315300e-01f, 1.06084108e-01f, 3.29639375e-01f, 1.92914271e+00f, -9.44518447e-01f, -3.58866096e-01f, -2.40045458e-01f, 8.29038844e-02f, 7.33507946e-02f, 2.21247768e+00f, -1.04422247e+00f, -2.90382564e-01f, 1.60184607e-01f, -1.22376010e-01f, 1.41215384e-01f, -8.66623223e-01f, -1.21185267e+00f, -3.32267553e-01f, -1.23379575e-02f, 1.47704169e-01f, 1.71752363e-01f, -2.16337180e+00f, 1.06295598e+00f, 3.39379787e-01f, -1.57032266e-01f, -1.76671252e-01f, 2.98528284e-01f, -1.63587892e+00f, 1.13015279e-01f, -5.13220668e-01f, -2.23600775e-01f, 1.34302452e-01f, -6.86482787e-02f, -2.27349687e+00f, 9.30155575e-01f, -2.81777829e-01f, -3.53451043e-01f, -1.24221750e-01f, -3.53568196e-01f, -2.42435384e+00f, 1.06687915e+00f, 8.03551003e-02f, 9.16700736e-02f, -2.42055550e-01f, -2.10907787e-01f, -1.86537051e+00f, 6.87952220e-01f, -2.30650395e-01f, -1.36705011e-01f, -2.51586258e-01f, -1.01378504e-02f, -1.76231384e+00f, 1.81300312e-01f, -2.54950047e-01f, -2.01426461e-01f, -2.94707809e-02f, -9.32057798e-02f, -1.90180457e+00f, 4.96002227e-01f, -8.35894346e-02f, 2.74861932e-01f, 5.77690154e-02f, -1.95984349e-01f, 2.05595493e+00f, -7.79390156e-01f, -2.34398488e-02f, -1.45796001e-01f, -3.68626058e-01f, -4.21529189e-02f, 1.64236093e+00f, -9.39127564e-01f, -3.74581426e-01f, 1.48215294e-01f, -1.02376573e-01f };
static const float MLP_B0[24] = { -1.24288291e-01f, 1.24928638e-01f, 1.51887387e-01f, 1.82620317e-01f, 2.23536879e-01f, -2.87248522e-01f, 4.11473736e-02f, -1.08694300e-01f, -1.19575700e-02f, -2.17652872e-01f, 3.25543284e-01f, -2.02513948e-01f, 1.60882547e-01f, 8.27388987e-02f, 7.70847276e-02f, -1.45773008e-01f, 2.59004146e-01f, 8.78873318e-02f, 5.42891137e-02f, -2.13930517e-01f, 1.55468181e-01f, -3.16937082e-02f, -8.92284438e-02f, 2.24022761e-01f };
static const float MLP_W1[576] = { 3.64734866e-02f, -2.30422765e-01f, -6.24363720e-02f, 2.75512617e-02f, 1.13682516e-01f, -1.42943179e-02f, -2.34798193e-01f, -1.08858861e-01f, -1.40070558e-01f, 5.64429862e-03f, 2.05578804e-01f, -1.85723856e-01f, 7.55485296e-02f, 5.95437177e-02f, 1.89273506e-01f, -1.13399215e-01f, 1.25307277e-01f, 7.50843808e-02f, 9.67210755e-02f, -5.50503470e-02f, -1.32122099e-01f, 1.95375562e-01f, -9.06196237e-02f, -4.26072329e-02f, 1.16258025e-01f, -1.43674165e-01f, 2.01993026e-02f, 7.91520439e-03f, 8.47027078e-03f, 2.85229683e-02f, -1.09509483e-01f, -5.62786795e-02f, -1.72930762e-01f, -1.78393185e-01f, 2.21553713e-01f, 8.80625919e-02f, 3.50606851e-02f, -1.92889318e-01f, 1.48073152e-01f, -1.71275422e-01f, -1.37722390e-02f, 1.00009106e-01f, 1.48362547e-01f, 8.34137648e-02f, -8.71598646e-02f, -8.19505230e-02f, -7.72153959e-02f, 1.89470634e-01f, -8.48954916e-02f, 3.12209427e-01f, 9.30749252e-02f, -2.59955078e-01f, -3.16339940e-01f, 2.42879570e-01f, -2.38155380e-01f, -5.34871481e-02f, -2.69741625e-01f, 1.62744954e-01f, 1.83331400e-01f, 4.03479896e-02f, -1.70058116e-01f, -3.03077966e-01f, -4.86970663e-01f, 2.16489941e-01f, 8.88530836e-02f, 2.57657140e-01f, 3.30456734e-01f, 8.75404552e-02f, 3.22088152e-02f, -1.15842326e-03f, -1.76668555e-01f, -1.75675154e-01f, 2.09287316e-01f, 5.70502393e-02f, 1.31215351e-02f, -9.57710668e-02f, -9.27951336e-02f, -2.22617492e-01f, -1.03740036e-01f, 4.88420501e-02f, -1.07959166e-01f, 8.15388933e-02f, -3.54060084e-02f, -1.80864722e-01f, -2.68235523e-02f, -5.39530069e-02f, -2.09936827e-01f, -2.49180719e-01f, 1.57664314e-01f, -2.80370414e-01f, -1.48557713e-02f, 9.80272610e-03f, 6.88683912e-02f, -2.30863392e-01f, 6.92694411e-02f, -8.51776004e-02f, 9.47219655e-02f, 2.07290739e-01f, -7.57077858e-02f, -5.91157302e-02f, -1.23705059e-01f, -1.86470419e-01f, 1.31890044e-01f, -2.04521954e-01f, 1.63704067e-01f, 1.82784170e-01f, 1.52394101e-01f, -9.90595743e-02f, -1.68038025e-01f, 2.98836809e-02f, -4.61163698e-03f, -1.22894727e-01f, -4.43234667e-02f, -4.39559296e-02f, -7.50407875e-02f, -8.36104378e-02f, 2.93221008e-02f, -2.57174164e-01f, -1.35676727e-01f, 1.33632496e-01f, 1.87878653e-01f, 2.27132533e-02f, -5.59924170e-02f, -9.66219753e-02f, -2.79663831e-01f, -1.77263305e-01f, -3.17938961e-02f, -9.08902064e-02f, -1.13851748e-01f, 2.41787150e-03f, -1.23479135e-01f, -1.72894483e-03f, -8.81474093e-02f, -1.06799349e-01f, -1.92111984e-01f, -4.70235460e-02f, -2.00978994e-01f, 1.33543625e-01f, -1.89180970e-01f, 6.88949451e-02f, -1.44154429e-01f, 5.29835410e-02f, 1.97110012e-01f, 4.00307076e-03f, -2.30632097e-01f, -2.66463216e-02f, 1.77869797e-01f, 6.79832697e-02f, 1.78530365e-01f, 2.52738297e-01f, -6.88894019e-02f, -9.70111229e-03f, -9.62660983e-02f, -7.46110976e-02f, 1.66459024e-01f, 5.37817702e-02f, -7.12794513e-02f, -2.11675420e-01f, 2.47627869e-02f, -1.77200601e-01f, -1.46856889e-01f, 4.94058691e-02f, 2.17095628e-01f, 6.52541891e-02f, -6.84786215e-02f, -1.78400636e-01f, 1.26770958e-01f, -1.33006185e-01f, -1.33294731e-01f, 7.59545043e-02f, -1.27185345e-01f, -9.25547034e-02f, -7.90005252e-02f, 7.07702786e-02f, -2.34887347e-01f, -1.12807870e-01f, -1.46554172e-01f, -7.27222189e-02f, 1.69828564e-01f, -1.61339771e-02f, -2.11540788e-01f, -5.10476418e-02f, 9.50669795e-02f, 1.29811063e-01f, 7.81028718e-02f, 1.60305560e-01f, -1.31244645e-01f, 7.71161914e-02f, 4.21566963e-02f, 2.12966770e-01f, -1.01879433e-01f, 1.61326110e-01f, -7.09720105e-02f, -2.83908874e-01f, -1.67908952e-01f, 5.87675646e-02f, 9.13212597e-02f, 1.01170518e-01f, -6.70721382e-02f, -1.91380709e-01f, -1.31748796e-01f, -7.28430599e-02f, 2.08596751e-01f, 1.22266203e-01f, -8.78794640e-02f, -9.49937329e-02f, 2.49938611e-02f, -1.28451422e-01f, 4.17360999e-02f, 9.31084082e-02f, 1.26991808e-01f, -1.92879632e-01f, 3.63068506e-02f, -3.75978164e-02f, 3.82133573e-02f, 1.67100012e-01f, 8.17740709e-03f, 2.75167853e-01f, -1.74892142e-01f, -1.45404235e-01f, 1.25182360e-01f, -8.02688599e-02f, 1.13478929e-01f, 2.83015277e-02f, 1.33497372e-01f, 1.73748672e-01f, 5.76988198e-02f, -1.16948061e-01f, -1.43893972e-01f, 1.06035739e-01f, 1.68865640e-02f, -1.36097267e-01f, -7.13227168e-02f, 1.10760033e-01f, -1.45050953e-03f, -5.52244298e-03f, -9.37386677e-02f, -2.00616434e-01f, -1.87999606e-01f, -5.45524955e-02f, -1.41107515e-01f, 1.18748464e-01f, -1.41694039e-01f, -1.38152599e-01f, 1.99650973e-01f, 1.15275241e-01f, 2.68972397e-01f, 7.12279081e-02f, 1.92034803e-02f, 1.67188182e-01f, -2.21930474e-01f, -7.60600641e-02f, -4.20619659e-02f, -6.15337230e-02f, -1.10903330e-01f, 1.06966689e-01f, 7.54448026e-02f, 5.33777811e-02f, -1.29899129e-01f, -1.38307676e-01f, -1.70695409e-01f, 1.11710519e-01f, 1.61362782e-01f, -5.12180701e-02f, -9.03799385e-03f, 2.23320127e-01f, -1.58858031e-01f, 1.34366065e-01f, -7.70517737e-02f, -7.67302737e-02f, 7.56996870e-02f, 2.78857327e-03f, -8.19963738e-02f, 1.54396042e-01f, -9.04416479e-03f, 1.07643895e-01f, 2.21833900e-01f, -2.87651997e-02f, -2.95975566e-01f, 1.72567472e-01f, 1.95793942e-01f, -1.69231802e-01f, -6.42720535e-02f, -2.31265038e-01f, -9.31044891e-02f, -1.61292151e-01f, 6.16469905e-02f, 5.37059270e-02f, -4.52835783e-02f, 3.48218292e-01f, 4.10023332e-02f, -1.66556731e-01f, -4.77649197e-02f, -1.69649837e-03f, 1.26039222e-01f, -5.32750897e-02f, 4.34610760e-03f, -3.01914737e-02f, -1.88146085e-01f, -6.46147132e-02f, 1.22151092e-01f, 2.30343163e-01f, -3.77553552e-02f, 1.00079641e-01f, 1.26815304e-01f, -1.12314686e-01f, -1.38527930e-01f, 8.29947367e-02f, -1.92038760e-01f, -5.85933700e-02f, -7.79763535e-02f, 3.44015993e-02f, 1.19284980e-01f, -5.03815189e-02f, -1.55775070e-01f, -1.90004590e-03f, -2.08296344e-01f, -1.19298160e-01f, 3.38336863e-02f, 2.72957124e-02f, 2.12723032e-01f, 2.45821461e-01f, -7.18619954e-03f, 1.69901237e-01f, -5.19911870e-02f, -2.52134893e-02f, -1.59548551e-01f, 3.87409031e-02f, 2.78201066e-02f, 1.48562521e-01f, -1.98921576e-01f, -6.58095032e-02f, -1.30241960e-01f, -5.42181544e-02f, 4.98421341e-02f, 6.38268590e-02f, 1.94469258e-01f, 4.17821079e-01f, -4.33346778e-02f, -1.45359471e-01f, -3.50335538e-02f, -1.45782292e-01f, 1.23831175e-01f, -8.87906924e-02f, -1.35847852e-01f, -1.08555369e-01f, -6.61623999e-02f, -1.45785555e-01f, 1.32508457e-01f, -5.10940887e-02f, 3.39354388e-02f, -1.40312538e-01f, -9.72366706e-03f, -1.05912216e-01f, 3.00251804e-02f, 3.15633640e-02f, -6.66400045e-02f, 1.92504339e-02f, -3.62490006e-02f, 1.26209915e-01f, -2.30963454e-02f, -7.62260258e-02f, 2.85137985e-02f, -9.32246372e-02f, -4.96255942e-02f, 3.02902251e-01f, -3.01482677e-02f, -1.41050313e-02f, -1.20349467e-01f, -1.88450813e-02f, -1.52313784e-01f, 1.93679273e-01f, -1.41892463e-01f, -1.37418941e-01f, 5.28878681e-02f, 5.73842935e-02f, 1.54040560e-01f, 6.83520511e-02f, 1.28733844e-01f, 2.01437220e-01f, 1.17848083e-01f, 6.39080405e-02f, -3.95746306e-02f, 5.86297251e-02f, -3.39498892e-02f, 5.05086966e-02f, -2.18573492e-02f, -8.19608271e-02f, 1.44655079e-01f, -5.39507866e-02f, 1.30690530e-01f, 9.20808166e-02f, 9.80932191e-02f, 1.59924313e-01f, 3.78136113e-02f, -2.42583349e-01f, -9.25051644e-02f, -7.46345446e-02f, -1.27850309e-01f, -6.24982752e-02f, -1.03333749e-01f, -1.56369284e-01f, -8.08355212e-02f, -2.28751510e-01f, 8.54220539e-02f, -1.35188267e-01f, 1.71937838e-01f, -4.74011600e-02f, 2.93710344e-02f, -4.65836190e-02f, -8.80917311e-02f, 1.70375239e-02f, 1.97290346e-01f, -2.45821297e-01f, 5.89512922e-02f, 1.58190772e-01f, 5.67213036e-02f, 1.88546218e-02f, -1.28000751e-01f, 2.52906196e-02f, 1.60408448e-02f, 1.02054730e-01f, 1.86425880e-01f, 1.35921076e-01f, -1.32963479e-01f, -8.67374241e-02f, -2.55772978e-01f, -2.03354239e-01f, -5.03166355e-02f, -2.62054384e-01f, 1.13218516e-01f, 6.51955255e-04f, -2.09927280e-02f, 2.20153064e-01f, -1.85151741e-01f, -7.93560818e-02f, -8.16780105e-02f, -2.29510978e-01f, -4.43721861e-02f, -3.95428874e-02f, 1.38324931e-01f, 1.84528962e-01f, 1.28111586e-01f, -1.78542569e-01f, -1.18698969e-01f, 2.13382140e-01f, -3.86664756e-02f, 2.85123067e-04f, 5.34180887e-02f, -2.05350563e-01f, -1.56178981e-01f, 1.54897749e-01f, -3.71597931e-02f, -1.87038496e-01f, -1.84397131e-01f, -1.10802799e-01f, 1.13265611e-01f, 4.41329889e-02f, 1.88824236e-02f, 1.15536056e-01f, -1.46062866e-01f, -4.90223616e-02f, 2.04033703e-02f, -9.63278562e-02f, 5.86704612e-02f, 1.31244376e-01f, -1.09595228e-02f, -2.06705719e-01f, -7.67983496e-02f, 8.78850091e-03f, -1.48496494e-01f, -1.29092500e-01f, 1.07075565e-01f, -2.70405322e-01f, 1.43456057e-01f, 4.35222313e-02f, -1.43954337e-01f, -3.01541775e-01f, 1.66656319e-02f, 4.08405252e-02f, 4.12907712e-02f, -1.88189283e-01f, 2.40110606e-01f, -3.69732119e-02f, 1.44966349e-01f, -1.81091316e-02f, -7.40537941e-02f, 1.99124329e-02f, -8.84917229e-02f, -2.18242228e-01f, 3.69276926e-02f, 1.26507431e-01f, -1.10501193e-01f, 3.00626438e-02f, -2.22767681e-01f, 9.12294909e-02f, 1.50027215e-01f, -4.56460267e-02f, 8.25041905e-02f, -5.26907817e-02f, 1.35412812e-01f, -2.11367965e-01f, -9.91127715e-02f, 1.02406658e-01f, 2.70161539e-01f, 1.84216142e-01f, -1.56429380e-01f, 1.45110324e-01f, -1.13155507e-01f, -7.06370696e-02f, -1.55411810e-01f, -5.16503751e-02f, 1.39186904e-01f, 1.59375500e-02f, -1.38119519e-01f, 3.65882702e-02f, -7.76891187e-02f, 1.81804284e-01f, -2.62157530e-01f, -3.14968526e-02f, -1.78544223e-01f, -8.88027400e-02f, -1.38662616e-02f, 1.77695289e-01f, 7.30430335e-02f, 3.90783213e-02f, 3.97633836e-02f, 8.79838020e-02f, 8.97667035e-02f, 7.92021528e-02f, -1.06942736e-01f, 1.33343875e-01f, 1.23646744e-01f, -5.26203066e-02f, -1.19683124e-01f, -1.21210799e-01f, 3.68284583e-02f, -1.21774353e-01f, 9.49940309e-02f, 1.25351027e-01f, -1.83646098e-01f, 6.06986769e-02f, 1.02009587e-01f, 8.92403796e-02f, 9.66522992e-02f, -1.79550186e-01f, 2.65519500e-01f, 2.02835962e-01f, 5.04409038e-02f, -1.05806217e-02f, -6.23995587e-02f, -3.90918627e-02f, 4.05098451e-03f, 8.84923488e-02f, 1.32338002e-01f, 2.37327024e-01f, -5.45902662e-02f, 8.98926854e-02f, -1.04132015e-02f, -2.55635381e-01f, -2.02192232e-01f, -2.39919975e-01f, 2.21457675e-01f, -2.85713315e-01f, -1.04655966e-01f, 5.22260144e-02f, 2.78880209e-01f, 9.12031531e-02f, -1.10280283e-01f, -1.94832280e-01f, 1.40865996e-01f, 1.13762796e-01f, 8.21814016e-02f, 5.83021119e-02f, -2.28790864e-02f, 2.48533025e-01f };
static const float MLP_B1[24] = { -1.14938244e-01f, -7.57161304e-02f, 1.33429706e-01f, -7.57059380e-02f, -1.18374176e-01f, 1.17334001e-01f, 5.39307967e-02f, 3.81978229e-03f, -8.72789696e-02f, 8.42142571e-03f, 1.18448392e-01f, -9.08901840e-02f, 7.51706213e-03f, 5.43362983e-02f, -6.22760542e-02f, 1.56186059e-01f, -5.78290634e-02f, -2.95857154e-02f, -1.99035816e-02f, -4.63813320e-02f, -1.42825499e-01f, 1.27454638e-01f, 2.90166959e-02f, -1.29684895e-01f };
static const float MLP_W2[24] = { 6.98218048e-02f, 4.83977832e-02f, 2.16573402e-01f, -3.37412022e-02f, -3.65874171e-02f, -1.21161051e-01f, 8.30960721e-02f, 2.09848508e-02f, 5.79545945e-02f, -6.08022846e-02f, -4.36620675e-02f, -4.98732403e-02f, -6.59628361e-02f, -6.75324202e-02f, -4.20623645e-02f, 3.22752260e-02f, -3.26309465e-02f, -7.95603991e-02f, -4.25030589e-02f, -1.18101444e-02f, 3.90246771e-02f, -6.48856759e-02f, 3.27394009e-02f, 7.60036334e-02f };
static const float MLP_B2[1] = { -1.96697116e-02f };

// --- 3. Core Hybrid Inference Step ---
typedef struct {
    float theta;
    float irr_cum;
} phys_edge_state_t;

static inline float phys_clampf(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline float phys_softplusf(float x, float beta) {
    float bx = beta * x;
    if (bx > 20.0f) {
        return x;
    }
    return log1pf(expf(bx)) / beta;
}

static inline float phys_edge_step(
    phys_edge_state_t *state,
    float irr_mm,
    float vpd_kpa,
    float light_norm,
    float temp_c
) {
    float theta = state->theta;
    float irr_cum = PHYS_IRR_DECAY * state->irr_cum + irr_mm;

    // Physics Core (SoilWaterPhysics)
    float Ep = phys_softplusf(PHYS_A0 + PHYS_A1 * vpd_kpa + PHYS_A2 * light_norm, 1.0f) * 0.045f;
    float r = (theta - PHYS_THETA_R) / (PHYS_THETA_FC - PHYS_THETA_R + 1e-6f);
    float r_clamped = phys_clampf(r, 1e-6f, 1.0f);
    float f_theta = powf(r_clamped, PHYS_P_EXP);

    float d_theta = PHYS_K_D * phys_softplusf(theta - PHYS_THETA_FC, 50.0f) * PHYS_Z;

    float net_water = irr_mm - (Ep * f_theta) - d_theta;
    float dt_theta = net_water / PHYS_Z;
    float theta_phys = phys_clampf(theta + dt_theta, 0.01f, 0.60f);

    // Residual MLP (6 -> 24 -> 24 -> 1, Tanh)
    float x[6] = {
        theta,
        irr_mm / 30.0f,
        irr_cum / 30.0f,
        vpd_kpa / 3.0f,
        light_norm,
        (temp_c - 20.0f) / 10.0f
    };

    float h1[24];
    for (int i = 0; i < 24; i++) {
        float sum = MLP_B0[i];
        for (int j = 0; j < 6; j++) {
            sum += MLP_W0[i * 6 + j] * x[j];
        }
        h1[i] = tanhf(sum);
    }

    float h2[24];
    for (int i = 0; i < 24; i++) {
        float sum = MLP_B1[i];
        for (int j = 0; j < 24; j++) {
            sum += MLP_W1[i * 24 + j] * h1[j];
        }
        h2[i] = tanhf(sum);
    }

    float raw_out = MLP_B2[0];
    for (int j = 0; j < 24; j++) {
        raw_out += MLP_W2[j] * h2[j];
    }

    float delta_nn = 0.05f * tanhf(raw_out);
    float theta_next = phys_clampf(theta_phys + delta_nn, 0.01f, 0.60f);

    state->theta = theta_next;
    state->irr_cum = irr_cum;
    return theta_next;
}

// --- 4. Dual-Horizon Physics-Informed Anomaly Detector (1-Step + 12-Step CUSUM) ---
typedef enum {
    PHYS_FAULT_NONE = 0,
    PHYS_FAULT_ABRUPT_ACTUATOR = 1,   // e.g. Pump clog / disconnected line
    PHYS_FAULT_INCIPIENT_DRIFT = 2    // e.g. Sensor drift / pot leak
} phys_fault_code_t;

typedef struct {
    float theta_meas;
    float irr_cmd;
    float irr_cum;
    float vpd_kpa;
    float light_norm;
    float temp_c;
} phys_hist_entry_t;

typedef struct {
    phys_hist_entry_t ring[PHYS_HORIZON];
    uint8_t head;
    uint8_t count;
    float irr_cum_acc;
    float cusum_pos;
    float cusum_neg;
    float cusum_slack;
    float tau_fast;
    float tau_slow;
    bool latched_alarm;
    phys_fault_code_t last_fault;
} phys_observer_t;

static inline void phys_observer_init(
    phys_observer_t *obs,
    float cusum_slack,
    float tau_fast,
    float tau_slow
) {
    obs->head = 0;
    obs->count = 0;
    obs->irr_cum_acc = 0.0f;
    obs->cusum_pos = 0.0f;
    obs->cusum_neg = 0.0f;
    obs->cusum_slack = cusum_slack;
    obs->tau_fast = tau_fast;
    obs->tau_slow = tau_slow;
    obs->latched_alarm = false;
    obs->last_fault = PHYS_FAULT_NONE;
}

static inline void phys_observer_reset_alarm(phys_observer_t *obs) {
    obs->cusum_pos = 0.0f;
    obs->cusum_neg = 0.0f;
    obs->latched_alarm = false;
    obs->last_fault = PHYS_FAULT_NONE;
}

/*
 * Ενημερώνει τον Dual-Horizon Detector σε κάθε βήμα t (5 min).
 * Καλείται ΠΡΙΝ αποφασιστεί η νέα εντολή ποτίσματος του βήματος t,
 * δίνοντας τη νέα μέτρηση theta_meas_t.
 */
static inline phys_fault_code_t phys_observer_update(
    phys_observer_t *obs,
    float theta_meas_t,
    float *out_fast_res,
    float *out_cusum_score
) {
    float fast_res = 0.0f;
    float cusum_score = 0.0f;

    if (obs->count > 0) {
        // Προηγούμενο δείγμα (t - 1)
        uint8_t prev_idx = (uint8_t)((obs->head + PHYS_HORIZON - 1) % PHYS_HORIZON);
        phys_hist_entry_t prev = obs->ring[prev_idx];

        phys_edge_state_t st1 = { prev.theta_meas, (prev.irr_cum - prev.irr_cmd) / PHYS_IRR_DECAY };
        float pred_1 = phys_edge_step(&st1, prev.irr_cmd, prev.vpd_kpa, prev.light_norm, prev.temp_c);
        fast_res = fabsf(theta_meas_t - pred_1);

        if (fast_res > obs->tau_fast) {
            obs->latched_alarm = true;
            obs->last_fault = PHYS_FAULT_ABRUPT_ACTUATOR;
        }
    }

    if (obs->count == PHYS_HORIZON) {
        // Παλαιότερο δείγμα στον ring buffer (t - 12)
        uint8_t oldest_idx = obs->head;
        phys_hist_entry_t oldest = obs->ring[oldest_idx];

        phys_edge_state_t st12 = {
            oldest.theta_meas,
            (oldest.irr_cum - oldest.irr_cmd) / PHYS_IRR_DECAY
        };

        for (uint8_t k = 0; k < PHYS_HORIZON; k++) {
            uint8_t idx = (uint8_t)((oldest_idx + k) % PHYS_HORIZON);
            phys_hist_entry_t e = obs->ring[idx];
            phys_edge_step(&st12, e.irr_cmd, e.vpd_kpa, e.light_norm, e.temp_c);
        }

        float res_12 = theta_meas_t - st12.theta;
        float cp = obs->cusum_pos + res_12 - obs->cusum_slack;
        float cn = obs->cusum_neg - res_12 - obs->cusum_slack;
        obs->cusum_pos = (cp > 0.0f) ? cp : 0.0f;
        obs->cusum_neg = (cn > 0.0f) ? cn : 0.0f;
        cusum_score = (obs->cusum_pos > obs->cusum_neg) ? obs->cusum_pos : obs->cusum_neg;

        if (cusum_score > obs->tau_slow) {
            obs->latched_alarm = true;
            if (obs->last_fault == PHYS_FAULT_NONE) {
                obs->last_fault = PHYS_FAULT_INCIPIENT_DRIFT;
            }
        }
    }

    if (out_fast_res) *out_fast_res = fast_res;
    if (out_cusum_score) *out_cusum_score = cusum_score;
    return obs->last_fault;
}

/* Καταχωρεί τις συνθήκες και την εντολή ποτίσματος του τρέχοντος βήματος t μετά τον έλεγχο. */
static inline void phys_observer_push_step(
    phys_observer_t *obs,
    float theta_meas_t,
    float irr_cmd_t,
    float vpd_kpa_t,
    float light_norm_t,
    float temp_c_t
) {
    obs->irr_cum_acc = PHYS_IRR_DECAY * obs->irr_cum_acc + irr_cmd_t;
    obs->ring[obs->head] = (phys_hist_entry_t){
        .theta_meas = theta_meas_t,
        .irr_cmd = irr_cmd_t,
        .irr_cum = obs->irr_cum_acc,
        .vpd_kpa = vpd_kpa_t,
        .light_norm = light_norm_t,
        .temp_c = temp_c_t
    };
    obs->head = (uint8_t)((obs->head + 1) % PHYS_HORIZON);
    if (obs->count < PHYS_HORIZON) {
        obs->count++;
    }
}

// --- 5. Zone-MPC Controller (12-Step Receding Horizon, Deadband + Switching Penalty) ---
typedef struct {
    float zone_low;
    float zone_high;
    float theta_stress;
    float w_zone;
    float w_stress;
    float w_drain;
    float w_water;
    float w_switch;
} phys_mpc_config_t;

static inline phys_mpc_config_t phys_mpc_default_config(void) {
    return (phys_mpc_config_t){
        .zone_low = 0.265f,
        .zone_high = 0.315f,
        .theta_stress = 0.250f,
        .w_zone = 40.0f,
        .w_stress = 300.0f,
        .w_drain = 100.0f,
        .w_water = 0.015f,
        .w_switch = 0.065f
    };
}

static inline float phys_mpc_select_action(
    const phys_mpc_config_t *cfg,
    float theta_init,
    float irr_cum_init,
    uint32_t t_step,
    float vpd_curr,
    float light_curr,
    float temp_curr
) {
    const float candidate_doses[5] = { 0.0f, 6.0f, 10.0f, 14.0f, 18.0f };
    const float two_pi = 6.283185307f;
    const float half_pi = 1.570796327f;

    float phase_now = two_pi * (float)(t_step % 288U) / 288.0f - half_pi;
    float sin_now = sinf(phase_now);
    if (sin_now < 0.15f) sin_now = 0.15f;

    float best_cost = 1e30f;
    float best_u = 0.0f;

    for (int c = 0; c < 5; c++) {
        float u0 = candidate_doses[c];
        phys_edge_state_t sim = { theta_init, irr_cum_init };
        float cost = cfg->w_water * u0 + ((u0 > 0.0f) ? cfg->w_switch : 0.0f);

        for (int k = 0; k < PHYS_HORIZON; k++) {
            float u_k = (k == 0) ? u0 : 0.0f;

            float phase_k = two_pi * (float)((t_step + (uint32_t)k) % 288U) / 288.0f - half_pi;
            float sin_k = sinf(phase_k);
            float ratio = ((sin_k > 0.0f) ? sin_k : 0.0f) / sin_now;
            ratio = phys_clampf(ratio, 0.2f, 1.4f);

            float vpd_k = vpd_curr * ratio;
            float light_k = phys_clampf(light_curr * ratio, 0.0f, 1.0f);

            float th = phys_edge_step(&sim, u_k, vpd_k, light_k, temp_curr);

            float low_viol = (cfg->zone_low > th) ? (cfg->zone_low - th) : 0.0f;
            float high_viol = (th > cfg->zone_high) ? (th - cfg->zone_high) : 0.0f;
            float zone_err = low_viol * low_viol + high_viol * high_viol;

            float stress_viol = (cfg->theta_stress > th) ? (cfg->theta_stress - th) : 0.0f;
            float drain_viol = (th > PHYS_THETA_FC) ? (th - PHYS_THETA_FC) : 0.0f;

            cost += cfg->w_zone * zone_err
                  + cfg->w_stress * (stress_viol * stress_viol)
                  + cfg->w_drain * (drain_viol * drain_viol);
        }

        if (cost < best_cost) {
            best_cost = cost;
            best_u = u0;
        }
    }

    return best_u;
}

#ifdef __cplusplus
}
#endif

#endif // PHYS_EDGE_MODEL_H
