import csv
import re
from collections import Counter
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
BUILD = Path(__file__).resolve().parent
SOURCE = (WORK.parent / 'Source/GfxMath.h').read_text(encoding='utf-8-sig').splitlines()
FAMILIES = ('vec2', 'vec3', 'vec4', 'Matrix4', 'Quaternion')
TYPE_PATTERN = re.compile(r'\b(vec2|vec3|vec4)(?:<|[fd]\b)')
BOUNDED = 'Use finite ordinary inputs and ordered bounds. Verify numerical agreement before timing.'
NORMAL = 'Use finite nonzero vectors whose norm and reciprocal are representable. Compare unit results with the agreed tolerance.'
RHS_LAYOUT = 'For mixed layouts, construct each operand from identical XYZ and keep the result in the dex left layout.'
FORMULA = 'Composition of Magnum operations. Report the exact expression and include its work if it forms the required result.'


def match(call, contract, kind='Match'):
    return kind, call, contract


def adapt(call, contract):
    return match(call, contract, 'Adapter')


def restricted(call, contract):
    return match(call, contract, 'Restricted')


def no(reason):
    return 'No match', '', reason


def metadata(reason):
    return 'Metadata', '', reason


def swizzle(family, name, line):
    source = SOURCE[line - 1]
    result = re.search(r'\b' + re.escape(name) + r'\(\).*?return\s*\{\s*([xyzwuvrgba](?:\s*,\s*[xyzwuvrgba])+)\s*\}', source)
    if not result:
        return None
    components = re.findall(r'[xyzwuvrgba]', result[1])
    aliases = {'u': 'x', 'v': 'y', 'r': 'x', 'g': 'y', 'b': 'z', 'a': 'w'}
    order = ', '.join(repr(aliases.get(c, c)) for c in components)
    return match(f'mm::gather<{order}>(a)', f'Copy {len(components)} coordinates in source return order. Treat every named spelling as an inventory entry.')


def vector_ctor(family, sig):
    n = int(family[-1])
    if sig == 'void ()':
        return match('M{}', 'Zero in every coordinate.')
    if sig == 'void (T)':
        return match('M(s)', 'Broadcast one scalar to all coordinates.')
    if 'Scalar' in sig and (sig == 'void (Scalar)' or '<Scalar>' in sig):
        return adapt('Construct the same M(s) or M(a) for each point', 'Dex broadcasts one scalar or scalar point into every independent SIMD lane. Compare the same number of output points.')
    if sig == f'void ({", ".join(["T"] * n)})':
        coords = ', '.join('xyzw'[:n])
        return match(f'M{{{coords}}}', 'Construct all coordinates. Supply an explicit W when the dex overload defaults it to zero.')
    if 'Value' in sig or 'const Q *' in sig:
        return adapt('M(p) for an array of exactly N scalars', 'Copy the input coordinates. Materialize a fixed-size source without reading outside valid storage. Keep any necessary copy in the timed path.')
    if 'Vector_t<' in sig:
        return no('Dex accepts a VCL native four-coordinate register. Magnum has no native-register constructor with that input representation.')
    if f'const {family}<' in sig:
        return match('M(a)', 'Copy the coordinates, converting each scalar to the result type when required. For same-precision mixed vec3 layouts only XYZ carries over.')
    if family == 'vec3' and 'vec4<T>' in sig:
        return match('a.xyz()', 'Copy XYZ and discard W.')
    if family == 'vec3' and sig == 'void (const vec2<T>, T)':
        return match('M{a, z}', 'Append Z. Use explicit zero for default Z.')
    if family == 'vec4' and sig.startswith('void (const vec3<'):
        return match('M{a, w}', 'Append W to XYZ. Use explicit zero for default W.')
    components = {
        'void (T, const vec2<T>)': 'x, a.x(), a.y()',
        'void (T, T, const vec2<T>)': 'x, y, a.x(), a.y()',
        'void (T, const vec2<T>, T)': 'x, a.x(), a.y(), w',
        'void (const vec2<T>, T, T)': 'a.x(), a.y(), z, w',
        'void (const vec2<T>, const vec2<T>)': 'a.x(), a.y(), b.x(), b.y()',
        'void (T, const vec3<T>)': 'x, a.x(), a.y(), a.z()',
    }
    if sig in components:
        return adapt(f'M{{{components[sig]}}}', 'Use Magnum coordinate accessors to assemble the same ordered coordinates.')
    raise ValueError((family, sig))


def vec_member(family, name, sig, line):
    if name.startswith(f'{family}<'):
        return vector_ctor(family, sig)
    if name.startswith('operator vec2<'):
        return match('M(a)', 'Construct the target-precision vector with converted coordinates.')
    sw = swizzle(family, name, line)
    if sw:
        return sw
    if name in {'size','elementtype'}:
        return metadata('Compile-time coordinate count or VCL type code. No runtime math case.')
    if name in {'operator[]','extract','insert','get_low','get_high','concatenate2'}:
        if name in {'get_low','get_high','concatenate2'}:
            return no('Splits or combines native SIMD lane storage. Magnum has no function for that lane representation.')
        calls = {'operator[]':'points[i]', 'extract':'points[i]', 'insert':'points[i] = p'}
        return adapt(calls[name], 'Storage workload on independent spatial lanes. Use an array of Magnum points since Magnum vector subscripting selects a coordinate. Scalar dex has one lane and results are full-point copies or assignments.')
    if name in {'get','set'}:
        if name == 'get' and sig.startswith('T ('):
            return match('a[I]', 'Compile-time index I must be in bounds. Return one coordinate.')
        if name == 'get':
            return match('mm::gather<I, J, ...>(a)', 'Compile-time indices select coordinates. Return the requested result dimension, including repeats.')
        if sig == 'void (T) noexcept':
            return match('a[I] = s', 'Assign one coordinate of an existing point.')
        return adapt('a = mm::scatter<I, J, ...>(a, mm::Vector<K, T>{s, t, ...})', 'Assign K selected coordinates in order. Preserve unselected coordinates. Last assignment to a repeated index wins.')
    if name == 'operator=':
        return match('a = b', 'Copy the vector into existing storage and observe the destination.')
    if name in {'operator+','operator-','operator*','operator/','operator+=','operator-=','operator*=','operator/='}:
        op = name[8:]
        if sig.endswith('() const noexcept'):
            return match(f'{op}a', 'Apply unary operation to each coordinate.')
        extra = ' Denominators must be nonzero and the quotient representable.' if '/' in op else ''
        if 'Other' in sig:
            extra += ' ' + RHS_LAYOUT
        return match(f'a {op} b', 'Coordinate-wise arithmetic. For compound cases, observe the updated vector.' + extra)
    if name in {'operator==','equals'}:
        return no('Dex tests exact floating equality, while Magnum operator== and mm::equal use TypeTraits<T>::equals with an epsilon. Exact equality needs a hand-written comparator.')
    cmp_ops = {'greaterThan':'>','greaterThanOrEquals':'>=','lessThan':'<','lessThanOrEquals':'<='}
    if name in cmp_ops:
        bit_test = f'(a {cmp_ops[name]} b)'
        if 'int)' in sig:
            return adapt(f'({bit_test} | ~mm::BitVector<4>{{static_cast<unsigned char>(selectedBits & 15)}}).all()', 'Ignore unselected coordinates and return one true/false value. An empty selection is true.')
        return match(f'{bit_test}.all()', 'Return true only when every coordinate satisfies the same relation.')
    if name in {'operator>','operator>=','operator<','operator<='}:
        return adapt(f'M(a {name[8:]} b)', 'Magnum returns a bit mask. Convert it to T-valued zeros and ones as part of the measured result.')
    if name in {'sum','prod','dot','length','lengthSquared','distance','distanceSquared','cross'}:
        pairs = {'sum':('a.sum()', 'Sum all coordinates.'), 'prod':('a.product()', 'Multiply all coordinates.'),
                 'dot':('mm::dot(a, b)', 'Dot product over all coordinates.'), 'length':('a.length()', 'Euclidean norm.'),
                 'lengthSquared':('a.dot()', 'Squared Euclidean norm without a square root.'),
                 'cross':('mm::cross(a, b)', 'Return the XYZ cross product.'),
                 'distance':('mm::Distance::pointPoint(a, b)', 'Return Euclidean distance.'),
                 'distanceSquared':('mm::Distance::pointPointSquared(a, b)', 'Return squared Euclidean distance.')}
        if family == 'vec4':
            if name in {'distance','distanceSquared'}:
                expr = '(a - b).length()' if name == 'distance' else '(a - b).dot()'
                return adapt(expr, 'All four coordinates participate. ' + FORMULA)
            if name == 'cross':
                return adapt('mm::cross(a.xyz(), b.xyz())', 'Compare only the three meaningful output coordinates. Dex does not specify a meaningful cross-product W.')
        return match(*pairs[name])
    if name in {'normalize','normalized','normalizex','normalizedx'}:
        call = 'a = a.normalized()' if name in {'normalize','normalizex'} else 'a.normalized()'
        tail = ' Dex adds epsilon to the norm, so verify a shared unit-result tolerance and record the bias.' if name in {'normalize','normalized'} else ' Dex handles zero with an epsilon fallback, which is outside the matched domain.'
        return restricted(call, NORMAL + tail)
    if name == 'withW':
        return adapt('M{a.xyz(), w}', 'Copy XYZ and replace W.')
    if name == 'lerp':
        return match('mm::lerp(a, b, t)', 'Linear interpolation of all four coordinates. Use finite data and verify the different evaluation order.')
    if name == 'nlerp':
        return restricted('mm::lerp(a, b, t).normalized()', 'All four coordinates. Interpolated vector must have a finite nonzero norm. ' + FORMULA)
    if name == 'slerp':
        return no('Dex uses spatial interpolation and zeros the source W before computing the angle. Magnum quaternion slerp has a different contract.')
    if name in {'load','load_a','store','store_a','load_partial','store_partial'}:
        if 'partial' in name:
            return no('Magnum has no count-limited vector transfer that preserves the untouched destination or zeroes the remaining coordinates on load.')
        if 'const double *' in sig:
            return adapt('a = M(mm::Vector<N, double>{p})', 'Read exactly N doubles and convert to float. Use a fixed-size array source.')
        call = 'a = M(p)' if name.startswith('load') else 'std::copy_n(a.data(), N, p)'
        return adapt(call, 'Transfer exactly N scalars. Use the same alignment guarantee on both inputs for aligned cases. Do not copy the fourth reserved slot for vec3.')
    if name in {'limit','limitRGB'}:
        return no('Dex scales by the largest signed coordinate above a threshold, optionally preserving W. Magnum vector resizing and coordinate clamping have different contracts.')
    if name in {'fast_unit_random','xyz_rand','xz_rand','xyzmult_rand'}:
        return no('No Magnum equivalent for the dex RNG state, coordinate draws, and output distribution contract.')
    if name in {'getR10','getG10','getB10','setR10','setG10','setB10','rgbGetT','rgbInvGetT','rgbSetW','rgbInvSetW','rgbFromW'}:
        return no('No equivalent for dex normalized 10-bit channel access or its packed RGB-in-W encoding.')
    raise ValueError((family, name, sig, line))


def vec_free(family, name, sig):
    if name in {'hadd','dot'}:
        return match('a.sum()' if name == 'hadd' else 'mm::dot(a, b)',
                     'The generic dex call resolves to the vec4 coordinate reduction. All four coordinates participate.')
    if name in {'copyArrayMasked','copyValueMasked'}:
        return no('Dex conditionally writes a destination and preserves unselected storage. Magnum value selection does not provide a conditional destination write.')
    if name.startswith('hash'):
        return no('Magnum has no matching numeric hash with the same dimensional mapping and output sequence.')
    if name == 'select':
        return match('mm::lerp(b, a, mask)', 'The Magnum Boolean lerp chooses its second argument for true. Select the whole point per lane.')
    if name == 'if_changeSign':
        return adapt('mm::lerp(a, -a, mask)', 'Negate the complete point for true and preserve the original otherwise. ' + FORMULA)
    if name in ('operator+','operator-','operator*','operator/'):
        op = name[8:]
        call = f's {op} a' if op in '*/' else f'M(s) {op} a'
        if op == '/':
            return restricted(call, 'All denominators nonzero. Dex substitutes an epsilon-based result for zero; Magnum follows ordinary division.')
        return adapt(call, 'Apply one scalar to every coordinate. Magnum may need an explicit splat.')
    if name in ('min','max'):
        call = f'mm::{name}(a, b)'
        if sig.endswith('(T, T, T)'):
            return adapt(f'mm::{name}(a, mm::{name}(b, c))', BOUNDED + ' ' + FORMULA)
        if sig.endswith('(T, T, T, T)'):
            return adapt(f'mm::{name}(a, mm::{name}(b, mm::{name}(c, d)))', BOUNDED + ' ' + FORMULA)
        return match(call, BOUNDED + (' ' + RHS_LAYOUT if 'Other' in sig else ' Scalar b broadcasts for the vector-scalar case.'))
    if name in {'horizontal_min','horizontal_max','horizontal_min3','horizontal_max3','horizontal_add','horizontal_add3','add'}:
        call = 'sum' if 'add' in name else name.split('_')[1].removesuffix('3')
        return match(f'a{".xyz()" if name.endswith("3") else ""}.{call}()', 'Reduce XYZ only.' if name.endswith('3') else 'Reduce all coordinates into one scalar per point.')
    if name == 'max1':
        return no('Magnum maximum reduction yields a value. It has no matching one-hot coordinate result with the first-index tie policy.')
    if name in {'abs','floor','ceil','sqrt'}:
        return match(f'mm::{name}(a)', 'Apply to each coordinate. Use finite inputs and nonnegative coordinates for sqrt.')
    if name in {'exp','sin','cos'}:
        expr = f'mm::{name}(mm::Rad<T>{{coordinate}})' if name != 'exp' else 'mm::exp(coordinate)'
        return adapt(f'M{{{expr} for each coordinate}}', 'Magnum provides a scalar call. Invoke it on every coordinate in radians for sin and cos. Return a full vector.')
    if name == 'pow':
        if sig.endswith(', T) noexcept'):
            return match('mm::pow(a, exponent)', 'One runtime exponent for all coordinates. Use positive finite bases and finite representable results.')
        return adapt('M{mm::pow(a[i], b[i]) for each coordinate i}', 'One exponent per coordinate. Magnum provides scalar calls for this form. Use positive finite bases and finite representable results.')
    if name == 'trunc':
        return no('No Magnum trunc operation in the supplied header. Floor, ceil, and round use different rounding rules.')
    if name == 'approx_sqrt':
        return no('Magnum sqrt is the ordinary square root. No counterpart with the dex approximation and accuracy contract.')
    if name == 'sign':
        return restricted('mm::sign(a)', 'Exclude zero, negative zero and NaN. Magnum returns zero at zero; dex returns a unit sign.')
    if name == 'step':
        return adapt('M(value >= edge)', 'Convert the Magnum comparison bits to T-valued 0/1. Dex takes edge then value. Use finite inputs for a common scalar and SIMD domain.')
    if name in {'toFloat','toDouble','to_type'}:
        return match('M(a)', 'Cast each scalar to the target precision. Keep identity-precision copies separate from narrowing and widening.')
    if name == 'clamp':
        return match('mm::clamp(a, lo, hi)', BOUNDED + ' Return one clamped value per coordinate.')
    if name == 'saturate':
        return match('mm::clamp(a, T(0), T(1))', BOUNDED + ' Clamp all coordinates to [0, 1].')
    if name in {'lerp','mix'}:
        extra = ' For a scalar weight, call dex::mix(a, b, D(t)) so the weight broadcasts.' if name == 'mix' else ''
        return match('mm::lerp(a, b, t)', 'Return a linearly blended vector. Label scalar-weight and coordinate-weight cases separately and check evaluation-order differences.' + extra)
    if name == 'mod':
        return restricted('mm::fmod(a, b)', 'Use finite nonzero divisors and moderate quotients. Check against a reference and keep signed-zero or range effects visible because dex forms the quotient and product explicitly.')
    if name in {'fract','modulo','smoothstep','roundDownAligned','roundUpAligned'}:
        return no('No corresponding named operation with this fractional, cubic, or alignment contract in the supplied Magnum header.')
    if name.startswith('vec4'):
        positive = re.fullmatch(r'vec4(Pos|Neg)([XYZW])', name)
        if positive:
            coords = ['T(0)', 'T(0)', 'T(0)', 'w']
            if positive[2] != 'W':
                coords['XYZ'.index(positive[2])] = 'T(1)' if positive[1] == 'Pos' else 'T(-1)'
            return match('M{' + ', '.join(coords) + '}', 'Construct the named direction and preserve supplied W. The W-axis helpers default W to +1 or -1.')
        if name == 'vec4Zero':
            return match('M{T(0), T(0), T(0), w}', 'Construct zero XYZ and supplied W, which defaults to zero.')
    raise ValueError((family, name, sig))


def matrix(name, sig):
    if name.startswith('Matrix4<'):
        if sig == 'void ()':
            return metadata('Dex leaves the matrix uninitialized. Magnum NoInit is equivalent storage initialization. No defined computed matrix to time.')
        if sig == 'void (int)':
            return match('M{}', 'Construct identity. The dex int argument is a tag and does not set a diagonal value.')
        if 'const Matrix4' in sig:
            return match('M(a)', 'Copy all matrix columns.')
        if 'Vector_t<' in sig:
            return no('Native VCL columns form the input representation. Magnum has no native-register matrix constructor.')
        if 'vec3<' in sig:
            return adapt('M{V4{c0,0}, V4{c1,0}, V4{c2,0}, V4{0,0,0,1}}', 'Assemble three basis columns and an identity translation column.')
        return match('M{c0, c1, c2, c3}', 'Use identical column order; supply an explicit identity fourth column where dex defaults it.')
    if name in ('transformPoint','operator*'):
        if 'vec4<' in sig:
            return adapt('m * V4{p.xyz(), T(1)}', 'Replace input W with one, multiply, and observe all four output components. No perspective divide.')
        return restricted('m.transformPoint(p)', 'Use affine matrices with output W equal to one. Dex drops W without dividing; Magnum divides by it. Separate layouts in the results.')
    if name == 'transformPointCartesian':
        if 'vec4<' in sig:
            return adapt('const auto h = m * V4{p.xyz(),T(1)}; h / h.w()', 'Perform the homogeneous divide and return XYZW. Use nonzero finite output W and retain the output precision.')
        if 'V3_t<' in sig:
            return adapt('m.transformPoint(points[i]) for i = 0..3', 'Four independent points through one matrix. Nonzero finite output W. Record precision and representation.')
        return match('m.transformPoint(p)', 'Force input W to one and divide XYZ by output W. Require nonzero finite W. Match matrix and point precision for the primary case.')
    if name == 'transformDir':
        if 'vec4<' in sig:
            return adapt('m * V4{p.xyz(), T(0)}', 'Force W to zero and keep computed W in the result. Retain the output precision.')
        if 'V3_t<' in sig:
            return adapt('m.transformVector(points[i]) for i = 0..3', 'Transform four independent directions with one matrix. Match precision and layout explicitly.')
        return match('m.transformVector(p)', 'Input W zero. Return XYZ and disregard translation. Match matrix and point precision or record the precision conversion.')
    if name in {'rotation','rotateAbsolute','thenRotate'}:
        call = 'M::rotation(mm::Rad<T>{-angle}, axisXYZ)'
        if name == 'thenRotate':
            call = f'm *= {call}'
        if name == 'rotateAbsolute':
            call += ' then replace m[0], m[1], m[2]'
        return restricted(call, 'Use a pre-normalized finite nonzero axis. Dex normalizes internally with epsilon and rotates in the opposite angle direction. Ignore input W. Compare results with tolerance.')
    if name in {'translation','scale','thenTranslate','thenScale'}:
        is_translate = name in ('translation','thenTranslate')
        arg = 'v.xyz()' if 'vec4<T>' in sig else 'V3(s)' if sig.endswith('(T)') or sig.endswith('&(T)') else 'v'
        expr = f'M::{"translation" if is_translate else "scaling"}({arg})'
        if name.startswith('then'):
            expr = f'm *= {expr}'
        return match(expr, 'Construct the corresponding affine matrix or right-multiply the existing matrix. Homogeneous scale or translation column W is one.')
    if name == 'multiply' and 'Vector_t<' in sig:
        return no('The native VCL register overload has no same-representation Magnum entry. See the public vec4 multiply overload.')
    if name == 'multiply' and 'T &)' in sig:
        return adapt('const auto h = m * p; V4{h.xyz(), replacementW}', 'Multiply all four input coordinates and overwrite output W from the read-only replacement value.')
    pairs = {
        'operator=': ('m = b', 'Copy all columns.'),
        'identity': ('M{}', 'Return identity.'),
        'setIdentity': ('m = M{}', 'Assign identity into the destination.'),
        'setInvIdentity': ('m = M{Magnum::IdentityInit, T(-1)}', 'Assign negative identity including homogeneous W.'),
        'getTranslation': ('m.translation()', 'Get XYZ of the fourth column.'),
        'getTranslation4': ('m[3]', 'Get all four entries of the fourth column.'),
        'translateAbsolute': ('m[3] = V4{translationXYZ, T(1)}', 'Replace translation and W; preserve the first three columns.'),
        'getScale': ('m.diagonal().xyz()', 'Return XYZ diagonal entries, even for rotated bases. Avoid Magnum scaling decomposition.'),
        'getScale4': ('V4{m.diagonal().xyz(), T(1)}', 'Return the XYZ diagonal with forced W = 1.'),
        'scaleAbsolute': ('m[0][0]=sx; m[1][1]=sy; m[2][2]=sz', 'Replace only XYZ diagonal entries. Keep all other values.'),
        'transpose': ('m = m.transposed()', 'Transpose into the destination.'),
        'transposed': ('m.transposed()', 'Return a transposed copy.'),
        'multipliedWith': ('m * b', 'Column-vector matrix product, with B applied first.'),
        'column': ('m[i & 3]', 'Project the same writable column reference with wrapped index.'),
    }
    if name in pairs:
        return match(*pairs[name])
    if name == 'multiply':
        return match('m *= b' if 'Matrix4<T> &' in sig else 'm * p', 'Observe the matrix product or all four output coordinates, respectively.')
    if name in ('inverseNoScale','inversedNoScale','inverse','inversed'):
        rigid = 'NoScale' in name
        call = 'm.invertedRigid()' if rigid else 'm.inverted()'
        if name in ('inverseNoScale','inverse'):
            call = 'm = ' + call
        domain = 'Use rigid affine matrices with a proper orthonormal basis.' if rigid else 'Use nonsingular affine transforms with mutually orthogonal scaled basis columns. Magnum accepts more general matrices, which are outside the paired domain.'
        return restricted(call, domain)
    if name in ('getEulerRotation','getEulerRotation4'):
        converted = 'V3{-T(angles.x()), -T(angles.y()), -T(angles.z())}'
        if name.endswith('4'):
            converted = f'V4{{{converted}, T(0)}}'
        return restricted(f'auto angles = Q::fromMatrix(m.rotationScaling()).toEuler(); {converted}',
                          'Composed Magnum conversion for proper rotation matrices away from the Euler singularity. Negate the right-handed angles for the dex convention and verify all three angles.')
    if name in ('rotationAlign','rotationAlign4'):
        return restricted('m = M::from(Q::rotation(sourceXYZ, targetXYZ).toMatrix(), V3{})',
                          'Composed Magnum rotation and matrix conversion. Use finite unit nonantiparallel directions. Dex takes target first and returns zero translation. Ignore caller W.')
    raise ValueError((name, sig))


def quaternion(name, sig):
    if name.startswith('Quaternion<'):
        if sig=='void ()':
            return match('Q{}', 'Construct identity (0,0,0,1).')
        if 'Quaternion<' in sig:
            return match('Q(a)', 'Copy all quaternion components.')
        if 'vec4<' in sig:
            return adapt('Q{a.xyz(), a.w()}', 'Construct from XYZW. W is the scalar part.')
        return adapt('Q{V3{x,y,z}, w}', 'Construct without normalization. W is the scalar part.')
    if name == 'operator=':
        return match('a = b', 'Copy all quaternion components.')
    if name == 'fromAxisAngle':
        return match('Q::rotation(mm::Rad<T>{angle}, axisXYZ)', 'Unit finite XYZ axis and same signed angle. Input axis W ignored by dex. Compare quaternion XYZW.')
    if name == 'operator*':
        if 'vec4<' in sig:
            return restricted('q.transformVector(p.xyz())', 'Use a finite nonzero quaternion with representable norm. Both rotate XYZ by q v q^-1. Dex discards input W. Observe the same XYZ output.')
        return match('a * b', 'Hamilton product. No implicit normalization; B acts first on a point.')
    if name in {'rotate','rotateSSE2'}:
        return restricted('q.transformVectorNormalized(p.xyz())', 'Unit quaternion, finite direction with W zero. Compare rotated XYZ. Full nonzero-W dex behavior has no matching Magnum output.')
    if name in {'normalize','normalized','normalizex','normalizedx'}:
        call = 'a = a.normalized()' if name in {'normalize','normalizex'} else 'a.normalized()'
        eps = ' Dex adds epsilon to nonzero length; validate the bias against the agreed tolerance.' if name in {'normalize','normalized'} else ' Exclude zero length, for which dex has a fallback.'
        return restricted(call, NORMAL + eps)
    if name == 'inverseUnitQ':
        return match('q.conjugated()', 'Flip the signs of XYZ and retain W. For rotation inverse, use a unit quaternion.')
    if name == 'inverse':
        return match('q.inverted()', 'Nonzero quaternion with representable squared norm and quotients. Conjugate divided by squared norm.')
    if name == 'slerp':
        call = 'a = mm::slerpShortestPath(a, b, t)' if sig.count('Quaternion<T>') == 2 and '&(' in sig else 'mm::slerpShortestPath(a, b, t)'
        return restricted(call, 'Unit inputs with t in [0,1]. Validate near-identical and negative-dot inputs separately. Compare the same orientation up to a common quaternion sign.')
    raise ValueError((name, sig))


def group_for_signature(signature):
    result = TYPE_PATTERN.findall(signature)
    return max(result, default=None)


def entries():
    generic = {'clamp','saturate','lerp','mix','smoothstep','fract','mod','modulo','roundDownAligned','roundUpAligned','to_type'}
    variants = {}
    for isa in ('sse2','avx2'):
        for raw in (BUILD / f'dex-{isa}.tsv').read_text(encoding='utf-8').splitlines():
            group, name, sig, line_text, _ = raw.split('\t')
            line = int(line_text)
            if not line:
                continue
            usable = [group] if group != 'free' else []
            if group == 'free':
                family = group_for_signature(sig)
                if family and (line >= 1063):
                    usable = [family]
                elif name in {'hadd','dot'}:
                    usable = ['vec4']
                elif name in {'copyArrayMasked','copyValueMasked'}:
                    usable = list(FAMILIES[:3])
                elif (name in generic or (name in {'min','max'} and sig.count(',') >= 2)) and '<' not in sig:
                    usable = list(FAMILIES[1:3] if name == 'to_type' else FAMILIES[:3])
            for family in usable:
                key = family, group, name, sig, line
                variants.setdefault(key, set()).add(isa)
    return variants


def type_scope(family, signature):
    """Scalar types to expand, subject to the overload's constraints."""
    if family in FAMILIES[:3]:
        n = family[-1]
        both = (f'vec{n}f, vec{n}fpc, vec{n}fpd', f'vec{n}d, vec{n}dpc, vec{n}dpd') if n == '3' else (f'vec{n}f', f'vec{n}d')
        f32 = re.search(rf'\bvec{n}(?:f\b|<float\b)', signature)
        f64 = re.search(rf'\bvec{n}(?:d\b|<double\b)', signature)
        if signature.startswith('void (typename std::enable_if_t') and 'const double *' in signature:
            return both[0], f'mm::Vector{n}<float>', 'double input, float output'
        if f32 and f64:
            return ', '.join(both), f'mm::Vector{n}<float/double>', 'cross-precision conversion'
        if f32:
            return both[0], f'mm::Vector{n}<float>', 'float'
        if f64:
            return both[1], f'mm::Vector{n}<double>', 'double'
        if ' (Scalar)' in signature or f'vec{n}<Scalar>' in signature:
            return f'vec{n}fN<N>, vec{n}dN<N> where supported', f'block of mm::Vector{n}<float/double>', 'scalar-to-lane broadcast'
        return ', '.join(both), f'mm::Vector{n}<float/double>', 'float and double'
    if family == 'Matrix4':
        return 'Matrix4f, Matrix4d', 'mm::Matrix4<float/double>', 'float and double'
    return 'Quatf, Quatd', 'mm::Quaternion<float/double>', 'float and double'


def main():
    inventory = []
    for (family, scope, name, signature, line), isas in sorted(entries().items(), key=lambda p: (FAMILIES.index(p[0][0]), p[0][4], p[0][2], p[0][3])):
        if scope == 'free':
            status, counterpart, contract = vec_free(family, name, signature)
        elif scope in FAMILIES[:3]:
            status, counterpart, contract = vec_member(family, name, signature, line)
        elif scope == 'Matrix4':
            status, counterpart, contract = matrix(name, signature)
        else:
            status, counterpart, contract = quaternion(name, signature)
        symbol = f'dex::{name}' if scope == 'free' else f'dex::{family}::{name.split("<")[0] if name.startswith(family + "<") else name}'
        types = type_scope(family, signature)
        inventory.append((family, symbol, signature, line, '+'.join(sorted(isas, reverse=True)), status, counterpart, contract, *types))
    with (WORK / 'benchmark-inventory.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('family','dex_api','dex_signature','gfxmath_line','isa','status','magnum_call','comparison_contract',
                         'dex_types','magnum_type','precision'))
        writer.writerows(inventory)
    counts = Counter((r[0],r[5]) for r in inventory)
    for family in FAMILIES:
        print(family, {status:n for (f,status),n in counts.items() if f==family})


if __name__ == '__main__':
    main()
