#pragma once
#include "Proto.H"
#include "hdf5.h"
#include "Inputs_Parsing.H"
#include <cstdio>
#include <cstdlib>
#include "MHD_BoundaryAverages.H"

using namespace Proto;

class MHDReader
{
private:
	// HDF5 operations must execute exactly once, even when NDEBUG is defined.
	static inline void checkHDF5(bool a_success, const char* a_operation)
	{
		if (a_success) return;
		std::fprintf(stderr, "MHDReader: HDF5 operation failed: %s\n", a_operation);
		std::fflush(stderr);
	#ifdef PR_MPI
		// A root-only read failure must also stop ranks waiting for its data.
		MPI_Abort(MPI_COMM_WORLD, 1);
	#endif
		std::abort();
	}

	MHD_BoundaryAverages m_boundaryAverages;
	struct LegacyBCCache
	{
		MBDisjointBoxLayout destinationLayout,sourceLayout;
		std::unique_ptr<MBLevelBoxData<double,8,HOST>> source;
		MBInterpOp op;
		int ranks = -1;
		int angularGhost = -1;
	};
	std::unique_ptr<LegacyBCCache> m_legacyBC;
	struct FrameBroadcastCache
	{
		int cachedLow = -1, cachedHigh = -1;
		BoxData<double,8,HOST> lowFrame, highFrame;
	};
	std::unique_ptr<FrameBroadcastCache> m_frames;
	int m_numFrames = 0;
public:
	inline MHDReader() {}

	std::vector<BoxData<double, 8, HOST>> BC_data;
	std::vector<BoxData<double, 8, HOST>> BC_data_extended;
	std::vector<double> dtheta;
	std::vector<double> theta;
	std::vector<double> phi;
	Box Box_BC;
        Array<double,NUMCOMPS> m_scalevars =
                  {RHO00,VEL00*RHO00,VEL00*RHO00,VEL00*RHO00,P00,B00,B00,B00};

	inline void file_to_BoxData_vec(std::string a_filename)
	{
		PR_TIMERS("MHDReader::file_to_BoxData_vec()");
		int rCoord = CUBED_SPHERE_SHELL_RADIAL_COORD;
		int thetaCoord = (rCoord + 1) % 3;
		int phiCoord   = (rCoord + 2) % 3;

		pout(0) << "Reading BC data from file: " << a_filename << endl;

		// Geometry can be read by all (small)
		m_boundaryAverages.clear();
		m_legacyBC.reset();
		m_frames.reset();
		readGeom(dtheta, a_filename, /*parallel_open=*/true);
		readTheta(theta, a_filename, /*parallel_open=*/true);
		readPhi(phi, a_filename, /*parallel_open=*/true);
		Box_BC = readDomain(a_filename, /*parallel_open=*/true);

		// Build rotated BT box (same on all ranks)
		Point LT = Box_BC.low();
		LT[thetaCoord] = Box_BC.low()[phiCoord];
		LT[phiCoord]   = Box_BC.low()[thetaCoord];
		Point HT = Box_BC.high();
		HT[thetaCoord] = Box_BC.high()[phiCoord];
		HT[phiCoord]   = Box_BC.high()[thetaCoord];
		Box BT(LT, HT);

		// Extended box (same on all ranks)
		Point high = BT.high();
		high[phiCoord] = 2 * (BT.high()[phiCoord] + 1) - 1;
		Point low  = BT.low();
		low[phiCoord]  = -1;
		Box bx2(low, high);

		// Only rank 0 reads & prepares data frames
		if (procID() == 0)
		{
			// readData(BC_data, a_filename);
			readData(BC_data, a_filename, /*parallel_open=*/false);  // root-only serial open
			int force_single_frame = ParseInputs::get_BC_force_single_frame();
			if (force_single_frame == 1) BC_data.resize(1);

			// rotate theta<->phi into BT
			auto t = Point::Basis(thetaCoord);
			auto p = Point::Basis(phiCoord);
			CoordPermutation R{{t, p}, {p, t}};

			BC_data_extended.clear();
			BC_data_extended.resize(BC_data.size());

			for (int i = 0; i < (int)BC_data.size(); ++i)
			{
				BC_data[i].rotate(BT, R);

				// define & init extended on root only
				BC_data_extended[i].define(bx2);
				// for (int comp = 0; comp < 8; ++comp) {
				// 	BC_data_extended[i].setVal(m_scalevars[comp], bx2, comp);
				// }
				// wrap copy: [BT] at offset + direct copy
				BC_data[i].copyTo(BC_data_extended[i], BT, Point::Basis(phiCoord) * (BT.high()[phiCoord] + 1));
				BC_data[i].copyTo(BC_data_extended[i]);
				// Complete the periodic buffer, including its -1 longitude
				// plane, before copying/broadcasting the entire allocation.
				Point wrapLow = BT.low();
				wrapLow[phiCoord] = BT.high()[phiCoord];
				BC_data[i].copyTo(BC_data_extended[i], Box(wrapLow, BT.high()),
					Point::Basis(phiCoord) * (-BT.sizes()[phiCoord]));
			}
			
		}
		m_numFrames = procID() == 0 ? int(BC_data_extended.size()) : 0;
#ifdef PR_MPI
		// File metadata is immutable between reloads. Share it once instead
		// of synchronizing every rank at every RK-stage boundary fill.
		MPI_Bcast(&m_numFrames, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif
		pout(0) << "Geometric + BC frames prepared on rank 0." << endl;
		barrier();
		// All ranks keep these shapes for later
		Box_BC = BT;
	}

	// helper: broadcast a BoxData buffer (contiguous doubles)
	inline void bcast_boxdata(BoxData<double,8,HOST>& buf, int root=0)
	{
	#ifdef PR_MPI
		// Broadcast in chunks if ever larger than INT_MAX elements (rare)
		const size_t nElems = (size_t)buf.size();  // (#cells * 8)
		double* ptr = buf.data();
		const size_t INT_MAX_ELEMS = (size_t)std::numeric_limits<int>::max();
		size_t off = 0;
		while (off < nElems) {
			size_t chunk = std::min(nElems - off, INT_MAX_ELEMS);
			MPI_Bcast(ptr + off, (int)chunk, MPI_DOUBLE, root, MPI_COMM_WORLD);
			off += chunk;
		}
	#else
		(void)buf; (void)root; // no-op in serial
	#endif
	}

	// Using this instead of Stencil-based fractional shift for BoxData increased speed significantly
	template <typename T, MemType MEM>
	inline void
	apply_frac_shift_phi(BoxData<T,NUMCOMPS,MEM>       & a_out,
						BoxData<T,NUMCOMPS,MEM>       & a_src,
						int                             a_phiCoord,
						int                             cells_to_rotate,
						double                          a_frac)
	{
		PR_TIMERS("MHDReader::apply_frac_shift_phi");
		// integer part: view shifted by cells_to_rotate
		auto base = alias(a_src, Point::Basis(a_phiCoord) * -cells_to_rotate);

		// neighbor for fractional part (like your old in_left)
		auto base_left = alias(base, Point::Basis(a_phiCoord) * 1);

		forallInPlace(
			[=] PROTO_LAMBDA(Var<T,NUMCOMPS,MEM>       & out,
							const Var<T,NUMCOMPS,MEM> & v0,
							const Var<T,NUMCOMPS,MEM> & v1)
			{
				for (int c = 0; c < NUMCOMPS; ++c)
				{
					out(c) =
						(T(1.0) - T(a_frac)) * v0(c)
					+ T(a_frac)            * v1(c);
				}
			},
			a_out, base, base_left);
	}

	// Preserve the two spatial lerps and the temporal lerp, but keep their
	// intermediate values in registers instead of two full rotated arrays.
	template<typename T, MemType MEM>
	inline void interpolate_rotated_frames(BoxData<T,NUMCOMPS,MEM>& out,
		BoxData<T,NUMCOMPS,MEM>& low, BoxData<T,NUMCOMPS,MEM>& high,
		int phiCoord, int lowShift, int highShift,
		double lowFraction, double highFraction, double timeFraction)
	{
		PR_TIMERS("MHDReader::interpolate_rotated_frames");
		const auto lo = alias(low, Point::Basis(phiCoord)*(-lowShift));
		const auto lom = alias(low, Point::Basis(phiCoord)*(1-lowShift));
		const auto hi = alias(high, Point::Basis(phiCoord)*(-highShift));
		const auto him = alias(high, Point::Basis(phiCoord)*(1-highShift));
		forallInPlace([] PROTO_LAMBDA(Var<T,NUMCOMPS,MEM>& out,
			const Var<T,NUMCOMPS,MEM>& lo, const Var<T,NUMCOMPS,MEM>& lom,
			const Var<T,NUMCOMPS,MEM>& hi, const Var<T,NUMCOMPS,MEM>& him,
			double fl, double fh, double ft)
		{
			for (int c=0; c<NUMCOMPS; ++c)
			{
				const T l = (T(1)-T(fl))*lo(c) + T(fl)*lom(c);
				const T h = (T(1)-T(fh))*hi(c) + T(fh)*him(c);
				out(c) = ft*h + (1.0-ft)*l;
			}
		}, out, lo, lom, hi, him, lowFraction, highFraction, timeFraction);
	}

	// With BC_conserved_averages enabled, initialization requests centered
	// primitive samples and stage fills request native conserved ghost averages
	// (center values when spatial_order=2).
	// The default path retains the earlier point-sampled primitive BC strip.
	template <typename T, MemType MEM>
	inline void BoxData_to_BC(MBLevelBoxData<T, 8, MEM> &a_dstData,
							const MBLevelMap<MBMap_CubedSphereShell<MEM>, MEM> &a_map,
							T a_time, bool a_conservedAverages = false,
							std::vector<BoxData<T,8,MEM>>* a_innerStrips = nullptr)
	{
		PR_TIMERS("MHDReader::BoxData_to_BC");
		HDF5Handler h5;
		int rCoord = CUBED_SPHERE_SHELL_RADIAL_COORD;
		int thetaCoord = (rCoord + 1) % 3;
		int phiCoord = (rCoord + 2) % 3;

		// --- minimal change: define boxes without touching BC_data[...] on non-root
		Box bx1 = Box_BC;  // was: BC_data[0].box()
		Point eHigh = bx1.high(); eHigh[phiCoord] = 2*(bx1.high()[phiCoord] + 1) - 1;
		Point eLow  = bx1.low();  eLow [phiCoord] = -1;
		Box bx2(eLow, eHigh);     // was: BC_data_extended[0].box()
		// Compact O2 outputs follow local layout iteration order. Ranks with
		// no inner boundary still receive every frame broadcast, but need no
		// local rotation, temporal interpolation, or destination remapping.
		const bool needed = !a_innerStrips || std::any_of(
			a_innerStrips->begin(),a_innerStrips->end(),
			[](const auto& strip) { return strip.box().size()!=0; });
		BoxData<double, 8, HOST> data_0;
		if (needed) data_0.defineForOverwrite(bx1);

		Point high = bx1.high();
		int domainSizez = high[phiCoord] + 1;
		const int num_frames = m_numFrames;
		PROTO_ASSERT(num_frames > 0, "MHDReader::BoxData_to_BC | No BC frames available on rank 0.");

		if (!m_frames) m_frames = std::make_unique<FrameBroadcastCache>();
		auto& s_frameBroadcast = *m_frames;

		auto ensure_frame_boxes = [&](const Box& bx)
		{
			if (s_frameBroadcast.lowFrame.box() != bx)
			{
				s_frameBroadcast.lowFrame.define(bx);
				s_frameBroadcast.highFrame.define(bx);
				s_frameBroadcast.cachedLow = s_frameBroadcast.cachedHigh = -1;
			}
		};

		auto get_broadcast_frame = [&](int frameIdx, bool useLowSlot) -> BoxData<double, 8, HOST>&
		{
			PR_TIMERS("MHDReader::get_broadcast_frame");
			ensure_frame_boxes(bx2);
			int& cachedIdx = useLowSlot ? s_frameBroadcast.cachedLow : s_frameBroadcast.cachedHigh;
			BoxData<double, 8, HOST>& buffer = useLowSlot ? s_frameBroadcast.lowFrame : s_frameBroadcast.highFrame;
			if (cachedIdx != frameIdx)
			{
				if (procID() == 0)
				{
					PROTO_ASSERT(frameIdx >= 0 && frameIdx < (int)BC_data_extended.size(),
						"MHDReader::BoxData_to_BC | Requested frame %i out of range.", frameIdx);
					BC_data_extended[frameIdx].copyTo(buffer);
				}
				pout(0) << "Broadcasting BC frame " << frameIdx << " to all ranks." << endl;
				bcast_boxdata(buffer);
				cachedIdx = frameIdx;
			}
			return buffer;
		};

		int low_frame_now = (int)( (double)a_time / (ParseInputs::get_BC_cadence() * 3600.0) );
		if (num_frames == 1 || low_frame_now >= num_frames - 1)
		{

			// Rotate the data
			double carr_rot_time = 25.38 * 24 * 60 * 60; // Seconds
			// We should use sidereal time for this. 25.38 days. That's the rotation time from a fixed location.
			// Carrington rotation time (27.2753 days) is from Earth's prespective.
			double angle_to_rotate = fmod(360.0 * (double)a_time / carr_rot_time, 360.0);

			// Can use this if no rotation is needed
			// angle_to_rotate = 0;

			int cells_to_rotate = angle_to_rotate / (360.0 / domainSizez);
			double needed_fraction = angle_to_rotate / (360.0 / domainSizez) - cells_to_rotate;
			cells_to_rotate = cells_to_rotate % domainSizez;
			cells_to_rotate = domainSizez - cells_to_rotate;
			// if (procID()==0) {
				// if (num_frames == 1) BC_data_extended[0].copyTo(data_a, bx2, Point::Basis(phiCoord) * (-cells_to_rotate));
				// if (low_frame_now >= num_frames - 1) BC_data_extended[num_frames - 1].copyTo(data_a, bx2, Point::Basis(phiCoord) * (-cells_to_rotate));
				if (num_frames == 1)
				{
					auto& frame = get_broadcast_frame(0, /*useLowSlot=*/true);
					if (!needed) return;
					apply_frac_shift_phi<T, MEM>(data_0, frame, phiCoord, cells_to_rotate, needed_fraction);
				}
				else if (low_frame_now >= num_frames - 1)
				{
					auto& frame = get_broadcast_frame(num_frames - 1, /*useLowSlot=*/true);
					if (!needed) return;
					apply_frac_shift_phi<T, MEM>(data_0, frame, phiCoord, cells_to_rotate, needed_fraction);
				}
			// }
			// bcast_boxdata(data_a);
			// apply_frac_shift_phi<T, MEM>(BC_data_temp1, data_a, phiCoord, needed_fraction);
			// BC_data_temp1.copyTo(data_0);
			// BC_data_temp1.copyTo(data_0);
		}
		else
		{
			double h5_cadence = ParseInputs::get_BC_cadence();
			double time_temp = a_time;
			int low_frame = time_temp / (h5_cadence * 3600);
			int next_frame = low_frame + 1;
			PROTO_ASSERT(low_frame < num_frames,
									 "MHD_Set_Boundary_Values::interpolate_h5_BC | Error: next BC frame not available. %i >= %lu", low_frame, num_frames);
			double needed_fraction = (time_temp - (low_frame * h5_cadence * 3600)) / (h5_cadence * 3600);

                     
			// Rotate the data
			double carr_rot_time = 25.38 * 24 * 60 * 60; // Seconds
			// We should use sidereal time for this. 25.38 days. That's the rotation time from a fixed location.
			// Carrington rotation time (27.2753 days) is from Earth's prespective.
			
			int frames_rotate = ParseInputs::get_BC_frame_rotate();

			double effective_time1, effective_time2, angle_to_rotate1, angle_to_rotate2, needed_fraction1, needed_fraction2;
			int cells_to_rotate1, cells_to_rotate2;

			if (frames_rotate == 1){
				// Use this when frames rotate. Tae's WSA BCs have rotating frames.
				effective_time1 = 360 * (time_temp + low_frame * h5_cadence * 3600) / carr_rot_time;
				effective_time2 = 360 * (time_temp + next_frame * h5_cadence * 3600) / carr_rot_time; // Should effective time be the same for both? No, if frames rotate as well, Yes, if frames are fixed.
				angle_to_rotate1 = fmod(effective_time1, 360);
				angle_to_rotate2 = fmod(effective_time2, 360);
			}

			if (frames_rotate == 0){
				//In SWiG, frames are fixed. In that case, use this
				angle_to_rotate1 = fmod(360 * a_time / carr_rot_time, 360);
				angle_to_rotate2 = fmod(360 * a_time / carr_rot_time, 360);
			}

			cells_to_rotate1 = angle_to_rotate1 / (360.0 / domainSizez);
			cells_to_rotate2 = angle_to_rotate2 / (360.0 / domainSizez);
			needed_fraction1 = angle_to_rotate1 / (360.0 / domainSizez) - cells_to_rotate1;
			needed_fraction2 = angle_to_rotate2 / (360.0 / domainSizez) - cells_to_rotate2;
			cells_to_rotate1 = cells_to_rotate1 % domainSizez;
			cells_to_rotate2 = cells_to_rotate2 % domainSizez;
			cells_to_rotate1 = domainSizez - cells_to_rotate1;
			cells_to_rotate2 = domainSizez - cells_to_rotate2;

			// if(procID()==0) cout << " low_frame = " << low_frame << " needed_fraction = " << needed_fraction << " cells_to_rotate1 " << cells_to_rotate1 << " cells_to_rotate2 " << cells_to_rotate2 << endl;

			auto& lowFrameBuf = get_broadcast_frame(low_frame, /*useLowSlot=*/true);
			auto& highFrameBuf = get_broadcast_frame(next_frame, /*useLowSlot=*/false);
			if (!needed) return;

			interpolate_rotated_frames<T,MEM>(data_0,lowFrameBuf,highFrameBuf,
				phiCoord,cells_to_rotate1,cells_to_rotate2,
				needed_fraction1,needed_fraction2,needed_fraction);
		}

		if (ParseInputs::get_BC_conserved_averages() == 0
			&& ParseInputs::get_spatial_order() == 2)
		{
			// Match the center-valued basis used by the second-order operator.
			m_boundaryAverages.fillPoints(a_dstData,data_0,theta,phi,a_innerStrips);
		}
		else if (ParseInputs::get_BC_conserved_averages() == 0)
		{
			const auto& layout = a_dstData.layout();
			const Point ghost = a_dstData.ghost()[0];
			const int angularGhost = std::max(ghost[thetaCoord],ghost[phiCoord]);
			if (!m_legacyBC || m_legacyBC->ranks != numProc()
				|| &m_legacyBC->destinationLayout.partition() != &layout.partition()
				|| m_legacyBC->angularGhost != angularGhost)
			{
				m_legacyBC = std::make_unique<LegacyBCCache>();
				auto& cache = *m_legacyBC;
				cache.destinationLayout = layout;
				MBProblemDomain sourceDomain(numProc());
				for (BlockIndex block = 0; block < numProc(); ++block)
					sourceDomain.defineDomain(block,Box_BC.sizes());
				cache.sourceLayout = MBDisjointBoxLayout(sourceDomain,Box_BC.sizes());
				cache.source = std::make_unique<MBLevelBoxData<double,8,HOST>>(
					cache.sourceLayout,Point::Zeros());
				cache.op = CubedSphereShell::BCBilinearOp(
					a_map,cache.sourceLayout,dtheta,theta,phi,Side::Lo,angularGhost);
				cache.ranks = numProc();
				cache.angularGhost = angularGhost;
			}
			data_0.copyTo((*m_legacyBC->source)[*m_legacyBC->sourceLayout.begin()]);
			m_legacyBC->op.apply(a_dstData,*m_legacyBC->source);
		}
		else if (a_conservedAverages)
		{
			m_boundaryAverages.fill(a_dstData,data_0,theta,phi,a_innerStrips);
		}
		else
		{
			m_boundaryAverages.fillPoints(a_dstData,data_0,theta,phi,a_innerStrips);
		}
	}


	// add a bool flag to choose serial vs parallel open
	inline void readFile(hid_t* a_file, const std::string& a_filename, bool parallel_open)
	{
	#ifdef PR_MPI
		if (parallel_open) {
			// collective open on WORLD (call this ONLY when all ranks participate)
			hid_t p_access = H5Pcreate(H5P_FILE_ACCESS);
			checkHDF5(p_access >= 0, "H5Pcreate");
			checkHDF5(H5Pset_fapl_mpio(p_access, MPI_COMM_WORLD, MPI_INFO_NULL) >= 0, "H5Pset_fapl_mpio");
			*a_file = H5Fopen(a_filename.c_str(), H5F_ACC_RDONLY, p_access);
			checkHDF5(H5Pclose(p_access) >= 0, "H5Pclose");
		} else {
			// serial open (safe to call on rank 0 only)
			*a_file = H5Fopen(a_filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
		}
	#else
		*a_file = H5Fopen(a_filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
	#endif
		if (*a_file < 0) {
			pr_out() << "H5Fopen failed for: " << a_filename << "\n";
	#ifdef PR_MPI
			MPI_Abort(MPI_COMM_WORLD, 1);
	#else
			std::abort();
	#endif
		}
	}

	// small helper to avoid world barriers inside root-only paths
	inline void barrier_world_if_all(bool do_barrier) {
	#ifdef PR_MPI
		if (do_barrier) MPI_Barrier(MPI_COMM_WORLD);
	#endif
	}

	inline Box _readDomain(hid_t *a_file)
	{
		// READ NUM COMPONENTS
		// int numComps;
		// auto att_comps = H5Aopen(*a_file, "num_components", H5P_DEFAULT);
		// assert(H5Aread(att_comps, H5T_STD_I32LE, &numComps) >= 0);
		// assert(H5Aclose(att_comps) >= 0);

		// PROTO_ASSERT(numComps == C,
		//         "MHDReader::readLevel | Error: Incorrect number of components. %i != %i",
		//         C, numComps);

		// READ DOMAIN SIZES
		int domainSize[2];
		auto att_domain = H5Aopen(*a_file, "domain", H5P_DEFAULT);
		checkHDF5(att_domain >= 0, "H5Aopen");
		checkHDF5(H5Aread(att_domain, H5T_STD_I32LE, domainSize) >= 0, "H5Aread");
		checkHDF5(H5Aclose(att_domain) >= 0, "H5Aclose");

		int rCoord = CUBED_SPHERE_SHELL_RADIAL_COORD;
		int thetaCoord = (rCoord + 1) % 3;
		int phiCoord = (rCoord + 2) % 3;

		// these values are backwards in the data file
		Point sizes = Point::Ones();
		sizes[thetaCoord] = domainSize[0];
		sizes[phiCoord] = domainSize[1];

		return Box(sizes);
	}

	template <typename... Args>
	inline Box readDomain(
			std::string a_filename,
			Args... a_params)
	{
		hid_t file;
		readFile(&file, a_filename, a_params...);
		Box domainBox = _readDomain(&file);
		barrier();
		checkHDF5(H5Fclose(file) >= 0, "H5Fclose");
		return domainBox;
	}

	template <typename T, unsigned int C, MemType MEM, typename... Args>
	inline void readDataset(hid_t *a_file,
													BoxData<T, C, MEM> &a_data,
													int a_index)
	{
		hid_t H5T_T;
		HDF5Handler::getH5DataType<T>(&H5T_T);
		auto ds_data = H5Dopen2(*a_file, ("/data" + std::to_string(a_index)).c_str(), H5P_DEFAULT);
		checkHDF5(ds_data >= 0, "H5Dopen2");
		if (MEM == HOST)
		{
			checkHDF5(H5Dread(ds_data, H5T_T, H5S_ALL, H5S_ALL, H5P_DEFAULT, a_data.data()) >= 0, "H5Dread");
		}
		else
		{
			int dataSize = a_data.size();
			T *rawData = (T *)proto_malloc<HOST>(dataSize);
			checkHDF5(H5Dread(ds_data, H5T_T, H5S_ALL, H5S_ALL, H5P_DEFAULT, rawData) >= 0, "H5Dread");
			proto_memcpy<HOST, MEM>(rawData, a_data.data(), dataSize);
			proto_free<HOST>(rawData);
		}
		checkHDF5(H5Dclose(ds_data) >= 0, "H5Dclose");
	}

	template <typename T, unsigned int C, MemType MEM, typename... Args>
	inline void readData(
			BoxData<T, C, MEM> &a_data,
			std::string a_filename,
			Args... a_params)
	{
		hid_t file;
		readFile(&file, a_filename, a_params...);
		Box domainBox = _readDomain(&file);
		a_data.define(domainBox);
		readDataset(&file, a_data, 0);
		// barrier();
		checkHDF5(H5Fclose(file) >= 0, "H5Fclose");
	}

	template <typename T, unsigned int C, MemType MEM, typename... Args>
	inline void readData(
			std::vector<BoxData<T, C, MEM>> &a_data,
			std::string a_filename,
			Args... a_params)
	{
		hid_t file;
		readFile(&file, a_filename, a_params...);
		Box domainBox = _readDomain(&file);

		int numDatasets;
		auto att_domain = H5Aopen(file, "num_datasets", H5P_DEFAULT);
		checkHDF5(att_domain >= 0, "H5Aopen");
		checkHDF5(H5Aread(att_domain, H5T_STD_I32LE, &numDatasets) >= 0, "H5Aread");
		checkHDF5(H5Aclose(att_domain) >= 0, "H5Aclose");

		a_data.clear();
		a_data.resize(numDatasets);
		for (int ii = 0; ii < numDatasets; ii++)
		{
			a_data[ii].define(domainBox);
			readDataset(&file, a_data[ii], ii);
		}
		// barrier();
		checkHDF5(H5Fclose(file) >= 0, "H5Fclose");
	}

	template <typename T, typename... Args>
	inline void readGeom(
			std::vector<T> &a_data,
			std::string a_filename,
			Args... a_params)
	{
		PROTO_ASSERT(DIM == 3,
								 "MHDReader::readGeom | Error: Invalid for DIM != 3");

		PR_TIME("MHDReader::readGeom");
		hid_t file;
		readFile(&file, a_filename, a_params...);

		hid_t H5T_T;
		HDF5Handler::getH5DataType<T>(&H5T_T);

		// READ DOMAIN SIZES
		int domainSize[2];
		auto att_domain = H5Aopen(file, "domain", H5P_DEFAULT);
		checkHDF5(att_domain >= 0, "H5Aopen");
		checkHDF5(H5Aread(att_domain, H5T_STD_I32LE, domainSize) >= 0, "H5Aread");
		checkHDF5(H5Aclose(att_domain) >= 0, "H5Aclose");

		// READ DATA
		int dataSize = domainSize[1];
		auto ds_data = H5Dopen2(file, "/geometry/dtheta", H5P_DEFAULT);
		checkHDF5(ds_data >= 0, "H5Dopen2");

		// DEFINE VECTOR
		a_data.resize(dataSize);

		// READ DATA
		checkHDF5(H5Dread(ds_data, H5T_T, H5S_ALL, H5S_ALL, H5P_DEFAULT, &a_data[0]) >= 0, "H5Dread");

		// CLEAN UP
		checkHDF5(H5Dclose(ds_data) >= 0, "H5Dclose");
		barrier();
		checkHDF5(H5Fclose(file) >= 0, "H5Fclose");
	}

	template <typename T, typename... Args>
	inline void readTheta(
			std::vector<T> &a_data,
			std::string a_filename,
			Args... a_params)
	{
		PROTO_ASSERT(DIM == 3,
								 "MHDReader::readGeom | Error: Invalid for DIM != 3");

		PR_TIME("MHDReader::readGeom");
		hid_t file;
		readFile(&file, a_filename, a_params...);

		hid_t H5T_T;
		HDF5Handler::getH5DataType<T>(&H5T_T);

		// READ DOMAIN SIZES
		int domainSize[2];
		auto att_domain = H5Aopen(file, "domain", H5P_DEFAULT);
		checkHDF5(att_domain >= 0, "H5Aopen");
		checkHDF5(H5Aread(att_domain, H5T_STD_I32LE, domainSize) >= 0, "H5Aread");
		checkHDF5(H5Aclose(att_domain) >= 0, "H5Aclose");

		// READ DATA
		int dataSize = domainSize[1];
		auto ds_data = H5Dopen2(file, "/geometry/theta", H5P_DEFAULT);
		checkHDF5(ds_data >= 0, "H5Dopen2");

		// DEFINE VECTOR
		a_data.resize(dataSize);

		// READ DATA
		checkHDF5(H5Dread(ds_data, H5T_T, H5S_ALL, H5S_ALL, H5P_DEFAULT, &a_data[0]) >= 0, "H5Dread");

		// CLEAN UP
		checkHDF5(H5Dclose(ds_data) >= 0, "H5Dclose");
		barrier();
		checkHDF5(H5Fclose(file) >= 0, "H5Fclose");
	}

	template <typename T, typename... Args>
	inline void readPhi(
			std::vector<T> &a_data,
			std::string a_filename,
			Args... a_params)
	{
		PROTO_ASSERT(DIM == 3,
								 "MHDReader::readGeom | Error: Invalid for DIM != 3");

		PR_TIME("MHDReader::readGeom");
		hid_t file;
		readFile(&file, a_filename, a_params...);

		hid_t H5T_T;
		HDF5Handler::getH5DataType<T>(&H5T_T);

		// READ DOMAIN SIZES
		int domainSize[2];
		auto att_domain = H5Aopen(file, "domain", H5P_DEFAULT);
		checkHDF5(att_domain >= 0, "H5Aopen");
		checkHDF5(H5Aread(att_domain, H5T_STD_I32LE, domainSize) >= 0, "H5Aread");
		checkHDF5(H5Aclose(att_domain) >= 0, "H5Aclose");

		// READ DATA
		int dataSize = domainSize[0];
		auto ds_data = H5Dopen2(file, "/geometry/phi", H5P_DEFAULT);
		checkHDF5(ds_data >= 0, "H5Dopen2");

		// DEFINE VECTOR
		a_data.resize(dataSize);

		// READ DATA
		checkHDF5(H5Dread(ds_data, H5T_T, H5S_ALL, H5S_ALL, H5P_DEFAULT, &a_data[0]) >= 0, "H5Dread");

		// CLEAN UP
		checkHDF5(H5Dclose(ds_data) >= 0, "H5Dclose");
		barrier();
		checkHDF5(H5Fclose(file) >= 0, "H5Fclose");
	}
};
